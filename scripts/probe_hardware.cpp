#include <hip/hip_runtime.h>
#include <iostream>
int main() {
    hipDeviceProp_t p{};
    char pci[64]{};
    if (hipGetDeviceProperties(&p, 0) != hipSuccess ||
        hipDeviceGetPCIBusId(pci, sizeof(pci), 0) != hipSuccess) return 2;
    std::cout << "{\"pci_bus_id\":\"" << pci << "\",\"name\":\"" << p.name
              << "\",\"arch\":\"" << p.gcnArchName
              << "\",\"wavefront_size\":" << p.warpSize
              << ",\"compute_units\":" << p.multiProcessorCount
              << ",\"max_threads_per_block\":" << p.maxThreadsPerBlock
              << ",\"max_threads_per_compute_unit\":" << p.maxThreadsPerMultiProcessor
              << ",\"max_block_dimensions\":[" << p.maxThreadsDim[0] << "," << p.maxThreadsDim[1] << "," << p.maxThreadsDim[2]
              << "],\"max_grid_dimensions\":[" << p.maxGridSize[0] << "," << p.maxGridSize[1] << "," << p.maxGridSize[2]
              << "],\"shared_memory_per_block_bytes\":" << p.sharedMemPerBlock
              << ",\"shared_memory_per_compute_unit_bytes\":" << p.maxSharedMemoryPerMultiProcessor
              << ",\"registers_per_block\":" << p.regsPerBlock
              << ",\"device_memory_bytes\":" << p.totalGlobalMem
              << ",\"device_clock_khz\":" << p.clockRate
              << ",\"memory_clock_khz\":" << p.memoryClockRate
              << ",\"memory_bus_width_bits\":" << p.memoryBusWidth
              << "}\n";
}
