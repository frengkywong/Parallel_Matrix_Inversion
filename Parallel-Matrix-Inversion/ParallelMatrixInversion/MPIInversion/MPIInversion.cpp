#include "../DatasetReader.h"
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    int n = 0;
    std::vector<double> original, matrix;
    if (rank == 0) {
        std::cout << "MPI MATRIX INVERSION\n";
        if (!loadDataset(argc, argv, n, original)) n = 0;
        if (n > 0) {
            matrix.resize(n * 2 * n);
            for (int row = 0; row < n; ++row) {
                std::copy_n(original.begin() + row * n, n, matrix.begin() + row * 2 * n);
                matrix[row * 2 * n + n + row] = 1.0;
            }
        }
    }

    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (n == 0) {
        if (rank == 0) std::cerr << "Invalid matrix input.\n";
        MPI_Finalize();
        return 1;
    }

    const int width = 2 * n;
    matrix.resize(n * width);

    // Every rank starts with the same matrix. Only the owner may publish a row.
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    MPI_Bcast(matrix.data(), n * width, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    bool singular = false;

    for (int k = 0; k < n; ++k) {
        int pivot = k;
        for (int i = k + 1; i < n; ++i) {
            if (std::abs(matrix[i * width + k]) >
                std::abs(matrix[pivot * width + k])) pivot = i;
        }

        const double divisor = matrix[pivot * width + k];
        if (!std::isfinite(divisor) || std::abs(divisor) < 1e-10) {
            singular = true;
            break;
        }

        if (pivot != k) {
            std::swap_ranges(matrix.begin() + k * width,
                matrix.begin() + (k + 1) * width,
                matrix.begin() + pivot * width);
        }

        double* pivotRow = matrix.data() + k * width;
        for (int j = 0; j < width; ++j) pivotRow[j] /= divisor;

        for (int i = rank; i < n; i += processes) {
            if (i == k) continue;
            double* row = matrix.data() + i * width;
            const double factor = row[k];
            for (int j = 0; j < width; ++j) row[j] -= factor * pivotRow[j];
        }

        for (int i = 0; i < n; ++i) {
            if (i != k) {
                MPI_Bcast(matrix.data() + i * width, width, MPI_DOUBLE,
                    i % processes, MPI_COMM_WORLD);
            }
        }
    }

    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int passed = 0;
    if (rank == 0) {
        if (singular) {
            std::cout << "Matrix is singular or numerically singular.\n";
        }
        else {
            double maxResidual = 0;
            bool finite = true;
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    double sum = 0;
                    for (int k = 0; k < n; ++k) {
                        sum += original[i * n + k] * matrix[k * width + n + j];
                    }
                    finite = finite && std::isfinite(sum);
                    maxResidual = std::max(maxResidual, std::abs(sum - (i == j ? 1.0 : 0.0)));
                }
            }

            if (n <= 10) {
                std::cout << "\nInverse Matrix:\n" << std::fixed << std::setprecision(5);
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j) {
                        std::cout << std::setw(12) << matrix[i * width + n + j];
                    }
                    std::cout << '\n';
                }
            }

            passed = finite && maxResidual <= 1e-8;
            if (finite) std::cout << "\nMaximum Residual: " << std::scientific << std::setprecision(6) << maxResidual << '\n';
            else std::cout << "\nMaximum Residual: non-finite result\n";
            std::cout << "Validation: " << (passed ? "PASSED" : "FAILED") << '\n';
        }
        std::cout << "MPI Processes: " << processes << '\n'
            << "MPI Execution Time: " << std::fixed << std::setprecision(6)
            << seconds << " seconds\n";
    }

    MPI_Bcast(&passed, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return passed ? 0 : 1;
}
