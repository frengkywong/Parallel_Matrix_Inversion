#include "../DatasetReader.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <limits>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using Matrix = std::vector<std::vector<double>>;
using Clock = std::chrono::steady_clock;

bool invert(const Matrix& input, Matrix& inverse, bool parallelMode)
{
    const int n = static_cast<int>(input.size());
    Matrix augmented(n, std::vector<double>(2 * n));
    for (int row = 0; row < n; ++row) {
        std::copy(input[row].begin(), input[row].end(), augmented[row].begin());
        augmented[row][n + row] = 1.0;
    }

    for (int k = 0; k < n; ++k) {
        int pivot = k;
        for (int row = k + 1; row < n; ++row) {
            if (std::abs(augmented[row][k]) > std::abs(augmented[pivot][k]))
                pivot = row;
        }

        double divisor = augmented[pivot][k];
        if (!std::isfinite(divisor) || std::abs(divisor) < 1e-10)
            return false;

        std::swap(augmented[k], augmented[pivot]);
        for (double& value : augmented[k])
            value /= divisor;

#ifdef _OPENMP
#pragma omp parallel for if(parallelMode) schedule(static)
#endif
        for (int row = 0; row < n; ++row) {
            if (row == k) continue;
            double factor = augmented[row][k];
            for (int col = 0; col < 2 * n; ++col)
                augmented[row][col] -= factor * augmented[k][col];
        }
    }

    inverse.resize(n);
    for (int row = 0; row < n; ++row)
        inverse[row].assign(augmented[row].begin() + n, augmented[row].end());
    return true;
}

bool validate(const Matrix& input, const Matrix& inverse, double& maxResidual)
{
    const int n = static_cast<int>(input.size());
    maxResidual = 0.0;
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k)
                sum += input[row][k] * inverse[k][col];
            if (!std::isfinite(sum)) {
                maxResidual = std::numeric_limits<double>::infinity();
                return false;
            }
            maxResidual = std::max(maxResidual, std::abs(sum - (row == col ? 1.0 : 0.0)));
        }
    }
    return maxResidual <= 1e-8;
}

void printResidual(const char* label, double residual)
{
    std::cout << label << " Maximum Residual: ";
    if (std::isfinite(residual))
        std::cout << std::scientific << std::setprecision(6) << residual;
    else std::cout << "non-finite result";
    std::cout << '\n';
}

bool run(const Matrix& input, bool parallelMode, double& seconds, bool display)
{
    Matrix inverse;
    const auto start = Clock::now();
    const bool inverted = invert(input, inverse, parallelMode);
    seconds = std::chrono::duration<double>(Clock::now() - start).count();
    const char* label = parallelMode ? "OpenMP" : "Sequential";

    if (!inverted) {
        std::cerr << label << ": Matrix is singular or numerically singular.\n";
        return false;
    }
    if (display && input.size() <= 10) {
        std::cout << "\nInverse Matrix:\n";
        for (const auto& row : inverse) {
            for (double value : row)
                std::cout << std::fixed << std::setprecision(5) << std::setw(12) << value;
            std::cout << '\n';
        }
    }

    double maxResidual;
    const bool passed = validate(input, inverse, maxResidual);
    printResidual(label, maxResidual);
    std::cout << label << " Verification: " << (passed ? "PASSED" : "FAILED") << '\n'
              << label << " Time: " << std::fixed << std::setprecision(6)
              << seconds << " seconds\n";
    return passed;
}

bool readInteger(const char* prompt, int min, int max, int& value)
{
    std::string line;
    while (true) {
        std::cout << prompt;
        if (!std::getline(std::cin, line)) return false;

        std::istringstream input(line);
        char extra;
        if ((input >> value) && value >= min && value <= max && !(input >> extra))
            return true;

        std::cout << "Invalid input. Enter a whole number";
        if (max == (std::numeric_limits<int>::max)())
            std::cout << " of at least " << min;
        else
            std::cout << " from " << min << " to " << max;
        std::cout << " and try again.\n";
    }
}

int main(int argc, char** argv)
{
    int n = 0;
    std::vector<double> values;
    if (!loadDataset(argc, argv, n, values)) return 1;
    Matrix input(n, std::vector<double>(n));
    for (int row = 0; row < n; ++row)
        std::copy_n(values.begin() + row * n, n, input[row].begin());
    double sequentialSeconds;
#ifdef _OPENMP
    int threads;
    if (!readInteger("Enter number of OpenMP threads: ", 1,
                     (std::numeric_limits<int>::max)(), threads)) {
        std::cerr << "Input ended before a thread count was entered.\n";
        return 1;
    }
    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    int actualThreads = 1;
#pragma omp parallel
    {
#pragma omp single
        actualThreads = omp_get_num_threads();
    }

    if (!run(input, false, sequentialSeconds, false)) return 1;
    double parallelSeconds;
    if (!run(input, true, parallelSeconds, true)) return 1;
    std::cout << "OpenMP Threads: " << actualThreads << '\n';
    if (parallelSeconds > 0.0) {
        const double speedup = sequentialSeconds / parallelSeconds;
        std::cout << "Speedup: " << speedup << "x\n"
                  << "Efficiency: " << speedup / actualThreads * 100.0 << "%\n";
    }
    return 0;
#else
    return run(input, false, sequentialSeconds, true) ? 0 : 1;
#endif
}
