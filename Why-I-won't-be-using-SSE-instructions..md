## Benchmarks: SSE instructions for 128-bit add operation on x86_64
A stripped down (and vectorized) version of the u_very_long datatype is created for this benchmark. The original naive add `operator+` is imported and modified to be able to add the new vectorized form. A new function `add_fast` is created which uses SSE instructions to do the two required additions between the pair of higher-order 64 bits and the lower-order 64 bits in one go.

Each function is used to add 1 to an accumulator value 1 billion times. The time required for each 1 billion operations is measured and then divided by 1 billion to get the mean time taken (in nanoseconds) to complete one function call.

Attribute O3 is used for only the two addition functions. This is to ensure that the compiler does not pre-calculate the benchmark loops at compile time.

This test was also done with the original non-vectorized u_very_original. The data movement more manual, which I thought was the wrong way to use vector instructions so I changed to this test. The results were very similar and would've led to the same conclusion.

### Results: 
(benchmark.cpp is available at the bottom of this document.)
```
$ g++ -o benchmark benchmark.cpp
$ ./benchmark
Average duration per unit: 4.87055ns for naive add
Average duration per unit: 11.6037ns for SSE add

Verify number of operations (should be 2e9): 2000000000
```
I ran this many times and the results were in line with the example shown here.

### Conclusion:
I think the `operator+` function executes the additions with 'instruction pipelining' in the CPU making it very quick. The overhead from the movement of data to and from the vector registers is quite significant for `add_fast` and mitigates any advantage of performing two 64-bit adds in a single instruction. Vector instructions would probably be significantly faster at processing wider arrays multiple times.

##### Disclaimer: 
I'm very inexperienced at vector instructions, and I possibly did not do it well enough for it to outperform the naive implementation. I also could be wrong about how the CPU handles either function.

benchmark.cpp
```cpp
#include <cstdint>
#include <chrono>
#include <iostream>
#include <immintrin.h>

struct u_very_long {
public:
    /// 64 bit array with the higher order in position 0 and the lower order
    /// in position 1 i.e. {higher order 64-bits, lower order 64-bits}
    uint64_t x[2];

    /// @brief Constructor for datatype unsigned very long. Default value is 0
    /// @param hi the higher order 64-bits (as an unsigned 64-bit int)
    ///         lo the lower order 64-bits (as an unsigned 64-bit int)
    /// @returns an unsigned very long datatype which was constructed
    u_very_long(uint64_t hi = 0, uint64_t lo = 0) {
        x[0] = hi;
        x[1] = lo;
    }

    /// @brief Constructor to initialize from a given __m128i value
    /// @param a the given __m128i value
    u_very_long(__m128i a) {
        // Store the lower and higher 64 bits of val in x[1] and x[0] respectively
        _mm_storeu_si128((__m128i*)x, a);
    }

    /// Sets the current value to given value
    /// @param a given value
    u_very_long& operator=(const u_very_long& a) {
        x[0] = a.x[0];
        x[1] = a.x[1];
        return *this;
    }
    
    /// @brief Adds current u_very_long to given u_very_long
    /// @param a given u_very_long
    /// @return Sum of the two unsigned 128-bit numbers
    u_very_long __attribute__ ((optimize ("O3"))) operator+(const u_very_long& a) const {
        u_very_long answer;
        answer.x[1] = x[1] + a.x[1];
        answer.x[0] = x[0] + a.x[0] + ((__UINT64_MAX__ - a.x[1]) < x[1]);
        return answer;
    }

    /// @brief Adds current u_very_long to given u_very_long using vector instructions
    /// @param a given u_very_long
    /// @return Sum of the two unsigned 128-bit numbers
    u_very_long __attribute__ ((optimize ("O3"))) add_fast(const u_very_long& a) const {
        __m128i x = _mm_loadu_si128((__m128i*)this->x);
        __m128i y = _mm_loadu_si128((__m128i*)a.x);
        u_very_long answer = u_very_long(_mm_add_epi64(x, y));
        answer.x[1] += (__UINT64_MAX__ - a.x[1]) < x[1];
        return answer;
    }
};

/// @brief Calculates the time difference between start and end and prints to screen in ns
/// @param start the time when the benchmark was started
/// @param end the time when the benchmark ended
/// @param test_units how many units were processed during this period of the benchmark
/// @param data_string if you want to print extra data about what you benchmarked (optional)
void print_benchmark_time(std::chrono::_V2::system_clock::time_point start, 
    std::chrono::_V2::system_clock::time_point end,
    uint64_t test_units, char* data_string = (char*)"") {
    auto duration = end - start;
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(duration);
    float ns_fractional = static_cast<double>(ns.count()) / test_units;
    std::cout << "Average duration per unit: " << ns_fractional << "ns" << " for "
        << data_string << std::endl;
}

int main() {
    int billion = 1'000'000'000;
    u_very_long x(0, 0);
    u_very_long one(0, 1);
    auto start = std::chrono::high_resolution_clock::now();
    for(int i = 0; i < billion; ++i) {
        x = (x + one);
    }
    auto end = std::chrono::high_resolution_clock::now();
    print_benchmark_time(start, end, billion, (char*)"naive add");

    start = std::chrono::high_resolution_clock::now();
    for(int i = 0; i < billion; ++i) {
        x = x.add_fast(one);
    }
    end = std::chrono::high_resolution_clock::now();
    print_benchmark_time(start, end, billion, (char*)"SSE add");
    printf("\nVerify number of operations (should be 2e9): %ld\n", x.x[1]);
}
```