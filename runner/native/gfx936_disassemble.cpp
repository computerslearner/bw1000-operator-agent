// Decode one bounded gfx936 function from stdin using the installed DTK target.
// No device runtime, code loading or kernel execution.
#include <llvm-c/Disassembler.h>
#include <cstdio>
#include <iostream>
#include <iterator>
#include <vector>

extern "C" {
void LLVMInitializeLingShuTargetInfo();
void LLVMInitializeLingShuTargetMC();
void LLVMInitializeLingShuDisassembler();
}

int main() {
    LLVMInitializeLingShuTargetInfo();
    LLVMInitializeLingShuTargetMC();
    LLVMInitializeLingShuDisassembler();
    auto dc = LLVMCreateDisasmCPU("amdgcn-amd-amdhsa", "gfx936", nullptr, 0, nullptr, nullptr);
    if (!dc) return 1;
    std::vector<uint8_t> bytes(std::istreambuf_iterator<char>(std::cin), {});
    if (bytes.empty() || bytes.size() % 4) return 2;
    char text[4096];
    for (size_t pc = 0; pc < bytes.size();) {
        const auto n = LLVMDisasmInstruction(dc, bytes.data()+pc, bytes.size()-pc, pc, text, sizeof(text));
        if (!n || n % 4 || pc+n > bytes.size()) {
            std::fprintf(stderr, "Invalid instruction at %zu\n", pc);
            return 3;
        }
        std::printf("%08zx %s\n", pc, text);
        pc += n;
    }
    LLVMDisasmDispose(dc);
    return 0;
}
