// Trusted host binding for a validated, pointer-only HIP kernel.
#include <array>
#include <cstdint>
#include <vector>

#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime_api.h>
#include <torch/csrc/autograd/python_variable.h>
#include <pybind11/stl.h>

namespace {
py::object prepare(py::object owner, std::uintptr_t handle,
                   const std::array<unsigned, 7>& dims,
                   const std::vector<std::size_t>& indices, std::size_t arity) {
    if (!handle || indices.empty() || indices.size() > 32)
        throw py::value_error("invalid prepared launch");
    for (auto i : indices)
        if (i >= arity) throw py::value_error("kernel argument index out of bounds");

    // The owner keeps the resolved module alive. Only immutable launch data
    // survives a call; each thread packs its own current pointers on the stack.
    return py::cpp_function([owner, handle, dims, indices, arity](py::args args) {
        if (args.size() != arity) throw py::value_error("device argument count mismatch");
        std::array<void*, 32> packed;
        for (std::size_t i = 0; i < indices.size(); ++i) {
            auto arg = args[indices[i]].ptr();
            if (!THPVariable_Check(arg)) throw py::type_error("expected a device tensor");
            const auto& tensor = THPVariable_Unpack(arg);
            if (!tensor.is_cuda()) throw py::value_error("expected a HIP device tensor");
            packed[i] = tensor.data_ptr();
        }
        auto stream = c10::hip::getCurrentHIPStream().stream();
        std::size_t size = indices.size() * sizeof(void*);
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, packed.data(),
                         HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
        hipError_t status;
        {
            py::gil_scoped_release release;
            status = hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(handle),
                dims[0], dims[1], dims[2], dims[3], dims[4], dims[5], dims[6],
                stream, nullptr, extra);
        }
        if (status != hipSuccess)
            throw std::runtime_error(std::string("prepared HIP launch: ") + hipGetErrorString(status));
    });
}
}  // namespace

PYBIND11_MODULE(_hip_launch, m) {
    m.def("prepare", &prepare);
}
