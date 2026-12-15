#pragma once
/**
 * @file
 * @brief   Fast cosine / sine transforms used by the ePlace electrostatic
 *          density model (see eplace_solver.h).
 *
 * The electrostatic system in ePlace is solved spectrally: the density map is
 * expanded in a cosine basis (which implies Neumann boundary conditions, i.e.
 * no field leaves the device), the Poisson equation is solved per frequency,
 * and the potential / field maps are recovered with Inverse cosine / sine
 * series.
 *
 * All transforms here are un-normalized and defined directly by their series
 * so that the caller owns every scaling factor:
 *
 *      Forward:      X[k] = sum_n x[n] * cos(pi * k * (n + 1/2) / N)
 *      Inverse cos:  c[n] = sum_k X[k] * cos(pi * k * (n + 1/2) / N)
 *      Inverse sin:  s[n] = sum_k X[k] * sin(pi * k * (n + 1/2) / N)
 *
 * Each is computed with a single N-point complex FFT (Makhoul's method), so N
 * must be a power of two.
 */

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

/**
 * @brief 1D transforms of a fixed power-of-two length.
 *
 * This class is not thread safe since it owns scratch space which is reused
 * by every transform.
 */
class EPlaceDct1D {
  public:
    EPlaceDct1D() = default;

    /**
     * @brief Construct the transforms for sequences of length n.
     *
     *  @param n    The length of the sequences. Must be a power of two.
     */
    explicit EPlaceDct1D(size_t n)
        : N_(n)
        , Rev_(n)
        , Roots_(n / 2)
        , HalfShift_(n)
        , Buf_(n) {
        const double pi = std::acos(-1.0);

        // Bit-reversal permutation.
        size_t log2n = 0;
        while ((size_t(1) << log2n) < N_)
            log2n++;
        for (size_t i = 0; i < N_; i++) {
            size_t r = 0;
            for (size_t b = 0; b < log2n; b++) {
                if (i & (size_t(1) << b))
                    r |= size_t(1) << (log2n - 1 - b);
            }
            Rev_[i] = r;
        }

        // Roots of unity for the Forward FFT: exp(-2*pi*i*k/N).
        for (size_t k = 0; k < N_ / 2; k++) {
            double angle = -2.0 * pi * static_cast<double>(k) / static_cast<double>(N_);
            Roots_[k] = std::complex<double>(std::cos(angle), std::sin(angle));
        }

        // Half-sample shifts: exp(-i*pi*k/(2N)).
        for (size_t k = 0; k < N_; k++) {
            double angle = -pi * static_cast<double>(k) / (2.0 * static_cast<double>(N_));
            HalfShift_[k] = std::complex<double>(std::cos(angle), std::sin(angle));
        }
    }

    /// @brief The length of the sequences this object transforms.
    inline size_t Size() const { return N_; }

    /**
     * @brief Forward cosine transform: out[k] = sum_n in[n] cos(pi k (n+1/2) / N).
     *
     * in and out may alias.
     */
    inline void Forward(const double* in, double* out) {
        // Makhoul reordering: even samples ascending, odd samples descending.
        for (size_t i = 0; i < N_ / 2; i++) {
            Buf_[i] = in[2 * i];
            Buf_[N_ - 1 - i] = in[2 * i + 1];
        }
        Fft(false);
        for (size_t k = 0; k < N_; k++)
            out[k] = (HalfShift_[k] * Buf_[k]).real();
    }

    /**
     * @brief Inverse cosine and sine series of the same coefficients.
     *
     *      OutCos[n] = sum_k in[k] cos(pi k (n+1/2) / N)
     *      OutSin[n] = sum_k in[k] sin(pi k (n+1/2) / N)
     *
     * Either output may be nullptr if it is not needed. The outputs may alias
     * the input.
     */
    inline void Inverse(const double* in, double* OutCos, double* OutSin) {
        // W[k] = X[k] * exp(+i*pi*k/(2N)); then v[n] = sum_k W[k] exp(+2*pi*i*k*n/N).
        for (size_t k = 0; k < N_; k++)
            Buf_[k] = in[k] * std::conj(HalfShift_[k]);
        Fft(true);
        if (OutCos != nullptr) {
            for (size_t i = 0; i < N_ / 2; i++) {
                double even = Buf_[i].real();
                double odd = Buf_[N_ - 1 - i].real();
                OutCos[2 * i] = even;
                OutCos[2 * i + 1] = odd;
            }
        }
        if (OutSin != nullptr) {
            for (size_t i = 0; i < N_ / 2; i++) {
                double even = Buf_[i].imag();
                double odd = -Buf_[N_ - 1 - i].imag();
                OutSin[2 * i] = even;
                OutSin[2 * i + 1] = odd;
            }
        }
    }

  private:
    /**
     * @brief In-place, un-normalized radix-2 FFT of the scratch buffer.
     *
     *  @param Inverse  If true, uses the conjugate roots (exp(+2*pi*i*k/N)).
     */
    inline void Fft(bool Inverse) {
        for (size_t i = 0; i < N_; i++) {
            if (i < Rev_[i])
                std::swap(Buf_[i], Buf_[Rev_[i]]);
        }
        for (size_t len = 2; len <= N_; len <<= 1) {
            size_t half = len / 2;
            size_t step = N_ / len;
            for (size_t start = 0; start < N_; start += len) {
                for (size_t j = 0; j < half; j++) {
                    std::complex<double> w = Roots_[j * step];
                    if (Inverse)
                        w = std::conj(w);
                    std::complex<double> a = Buf_[start + j];
                    std::complex<double> b = Buf_[start + j + half] * w;
                    Buf_[start + j] = a + b;
                    Buf_[start + j + half] = a - b;
                }
            }
        }
    }

    /// @brief The length of the sequences.
    size_t N_ = 0;
    /// @brief Bit-reversal permutation of [0, n).
    std::vector<size_t> Rev_;
    /// @brief exp(-2*pi*i*k/N) for k in [0, N/2).
    std::vector<std::complex<double>> Roots_;
    /// @brief exp(-i*pi*k/(2N)) for k in [0, N).
    std::vector<std::complex<double>> HalfShift_;
    /// @brief Scratch buffer for the FFT.
    std::vector<std::complex<double>> Buf_;
};
