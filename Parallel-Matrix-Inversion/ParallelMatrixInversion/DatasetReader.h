#pragma once
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
inline bool loadDataset(int argc, char** argv, int& n, std::vector<double>& values) {
    std::string path;
    if (argc > 1) path = argv[1];
    else { std::cout << "Enter dataset file path: "; if (!std::getline(std::cin, path)) return false; }
    std::ifstream file(path);
    if (!(file >> n) || n < 1 || n > 2048) { std::cerr << "Cannot open dataset or invalid size: " << path << '\n'; return false; }
    values.resize(static_cast<size_t>(n) * n);
    for (double& v : values) if (!(file >> v) || !std::isfinite(v)) { std::cerr << "Invalid or incomplete dataset.\n"; return false; }
    std::string extra;
    if (file >> extra) { std::cerr << "Unexpected extra dataset values.\n"; return false; }
    std::cout << "Dataset: " << path << " | Matrix size: " << n << " x " << n << '\n';
    return true;
}
