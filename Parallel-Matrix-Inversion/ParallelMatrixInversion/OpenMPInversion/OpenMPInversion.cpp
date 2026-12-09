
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
        std::copy(input[row].begin(), input[row].end(),
            augmented[row].begin());
        augmented[row][n + row] = 1.0;
    }

    for (int k = 0; k < n; ++k) {
        int pivot = k;

        for (int row = k + 1; row < n; ++row) {
            if (std::abs(augmented[row][k]) >
                std::abs(augmented[pivot][k]))
                pivot = row;
        }

        double divisor = augmented[pivot][k];

        if (!std::isfinite(divisor) ||
            std::abs(divisor) < 1e-10)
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
                augmented[row][col] -=
                factor * augmented[k][col];
        }
    }

    inverse.resize(n);

    for (int row = 0; row < n; ++row)
        inverse[row].assign(
            augmented[row].begin() + n,
            augmented[row].end());

    return true;
}

bool validate(const Matrix& input,
    const Matrix& inverse,
    double& maxResidual)
{
    const int n = static_cast<int>(input.size());
    maxResidual = 0.0;

    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            double sum = 0.0;

            for (int k = 0; k < n; ++k)
                sum += input[row][k] * inverse[k][col];
        
            if (!std::isfinite(sum)) {
                maxResidual =
                    std::numeric_limits<double>::infinity();
                return false;
            }

            maxResidual = std::max(
                maxResidual,
                std::abs(sum - (row == col ? 1.0 : 0.0))
            );
        }
    }

    return maxResidual <= 1e-8;
}

bool positiveArgument(const char* text, int& value)
{
    std::istringstream input(text);
    char extra;

    return (input >> value) &&
        value > 0 &&
        !(input >> extra);
}

int benchmark(const Matrix& input, int repeats, int threads)
{
    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    int actualThreads = 1;

#pragma omp parallel
    {
#pragma omp single
        actualThreads = omp_get_num_threads();
    }

    double total = 0.0;
    double maxResidual = 0.0;
    bool passed = true;

    for (int trial = 1; trial <= repeats; ++trial) {
        Matrix inverse;

        const auto start = Clock::now();

        const bool ok = invert(input, inverse, true);

        const auto end = Clock::now();

        if (!ok) {
            std::cerr << "Inversion failed on trial "
                << trial << '\n';
            return 1;
        }

        total += std::chrono::duration<double>(
            end - start).count();

        double residual;

        const bool valid =
            validate(input, inverse, residual);

        maxResidual = std::max(maxResidual, residual);

        passed = passed && valid;
    }

    std::cout << "OpenMP Threads: " << actualThreads
        << "\nRepeats Trial: " << repeats
        << "\nMaximum Residual: "
        << std::scientific
        << std::setprecision(6)
        << maxResidual
        << "\nValidation: "
        << (passed ? "PASSED" : "FAILED")
        << "\nOpenMP Total Average Execution Time: "
        << std::fixed
        << std::setprecision(6)
        << total / repeats
        << " seconds\n";

    return passed ? 0 : 1;
}

bool readInteger(const char* prompt,
    int min, int max, int& value)
{
    std::string line;

    while (true) {
        std::cout << prompt;

        if (!std::getline(std::cin, line))
            return false;

        std::istringstream input(line);
        char extra;

        if ((input >> value) &&
            value >= min &&
            value <= max &&
            !(input >> extra))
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
    std::cout << "OPENMP PARALLEL MATRIX INVERSION\n";

    int n = 0;
    std::vector<double> values;

    if (!loadDataset(argc, argv, n, values))
        return 1;

    Matrix input(n, std::vector<double>(n));

    for (int row = 0; row < n; ++row)
        std::copy_n(
            values.begin() + row * n,
            n,
            input[row].begin()
        );

    if (argc > 2) {
        int repeats;
        int threads = omp_get_max_threads();

        if (argc > 4 ||
            !positiveArgument(argv[2], repeats) ||
            (argc == 4 &&
                !positiveArgument(argv[3], threads)))
            return 1;

        return benchmark(input, repeats, threads);
    }

    int threads;

    if (!readInteger(
        "Enter number of OpenMP threads: ",
        1,
        (std::numeric_limits<int>::max)(),
        threads))
        return 1;

    return benchmark(input, 1, threads);
}
