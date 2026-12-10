#include <fstream>
#include <iostream>
#include <vector>

// 将数组写到指定输出流：可以是终端，也可以是文件。
void write_array(std::ostream& out, const std::vector<int>& values) {
    out << "[";

    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << values[i];
    }

    out << "]";
}

int main() {
    std::vector<int> x = {-2, 0, 3};
    std::vector<int> y(x.size());

    for (std::size_t i = 0; i < x.size(); ++i) {
        if (x[i] < 0) {
            y[i] = 0;
        } else {
            y[i] = x[i];
        }
    }

    std::cout << "input: ";
    write_array(std::cout, x);
    std::cout << "\noutput: ";
    write_array(std::cout, y);
    std::cout << "\n";

    std::ofstream file("results/learning/01_reference/relu-cpp.json");
    if (!file) {
        std::cerr << "Failed to open result file\n";
        return 1;
    }

    file << "{\n  \"input\": ";
    write_array(file, x);
    file << ",\n  \"output\": ";
    write_array(file, y);
    file << "\n}\n";

    return 0;
}