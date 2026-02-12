// Copyright 2024 Tier IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// This code is licensed under CC0 1.0 Universal (Public Domain).
// You can use this without any limitation.
// https://creativecommons.org/publicdomain/zero/1.0/deed.en
// borrowed from https://proc-cpuinfo.fixstars.com/2019/02/cuda_smart_pointer/

#ifndef CUDA_BLACKBOARD__CUDA_UNIQUE_PTR_HPP_
#define CUDA_BLACKBOARD__CUDA_UNIQUE_PTR_HPP_

#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

#include <memory>
#include <sstream>
#include <stdexcept>
#include <type_traits>

#define CUDA_BLACKBOARD_CHECK_CUDA_ERROR(e) \
  (cuda_blackboard::cuda_check_error(e, __FILE__, __LINE__))

namespace cuda_blackboard
{

template <typename F, typename N>
void cuda_check_error(const ::cudaError_t e, F && f, N && n)
{
  if (e != ::cudaSuccess) {
    std::stringstream s;
    s << ::cudaGetErrorName(e) << " (" << e << ")@" << f << "#L" << n << ": "
      << ::cudaGetErrorString(e);
    throw std::runtime_error{s.str()};
  }
}

struct CudaDeleter
{
  void operator()(void * p) const
  {
    if (p) {
      CUDA_BLACKBOARD_CHECK_CUDA_ERROR(::cudaFree(p));
    }
  }
};

template <typename T>
using CudaUniquePtr = std::unique_ptr<T, CudaDeleter>;

template <typename T>
typename std::enable_if_t<std::is_array<T>::value, CudaUniquePtr<T>> make_unique(
  const std::size_t n)
{
  using U = typename std::remove_extent_t<T>;
  U * p;
  CUDA_BLACKBOARD_CHECK_CUDA_ERROR(::cudaMallocAsync(reinterpret_cast<void **>(&p), sizeof(U) * n, cudaStreamPerThread));
  CUDA_BLACKBOARD_CHECK_CUDA_ERROR(::cudaStreamSynchronize(cudaStreamPerThread));
  return CudaUniquePtr<T>{p};
}

template <typename T>
CudaUniquePtr<T> make_unique()
{
  T * p;
  CUDA_BLACKBOARD_CHECK_CUDA_ERROR(::cudaMallocAsync(reinterpret_cast<void **>(&p), sizeof(T), cudaStreamPerThread));
  CUDA_BLACKBOARD_CHECK_CUDA_ERROR(::cudaStreamSynchronize(cudaStreamPerThread));
  return CudaUniquePtr<T>{p};
}

/**
 * @brief 非同期解放を行うカスタムデリータ
 */
struct CudaAsyncDeleter {
    cudaStream_t stream = nullptr;

    CudaAsyncDeleter() = default;
/*
    CudaAsyncDeleter() = delete;
    CudaAsyncDeleter(const CudaAsyncDeleter&) = delete;
    CudaAsyncDeleter& operator=(const CudaAsyncDeleter&) = delete;
    CudaAsyncDeleter(CudaAsyncDeleter&&) noexcept = default;
    CudaAsyncDeleter& operator=(CudaAsyncDeleter&&) noexcept = default;
*/

    explicit CudaAsyncDeleter(cudaStream_t s) : stream(s) {}

    void operator()(void* ptr) const {
        if (ptr) {
            // cudaFreeAsync は単一オブジェクトでも配列でも共通
            CUDA_BLACKBOARD_CHECK_CUDA_ERROR(::cudaFreeAsync(ptr, stream));
        }
    }
};

/**
 * @brief デバイス非同期メモリ管理用 unique_ptr
 */
template <typename T>
using CudaAsyncUniquePtr = std::unique_ptr<T, CudaAsyncDeleter>;

/**
 * @brief 単一オブジェクト用 (make_unique_async<T>(stream))
 */
template <typename T>
typename std::enable_if<!std::is_array<T>::value, CudaAsyncUniquePtr<T>>::type
make_unique_async(cudaStream_t stream) {
    T* raw_ptr = nullptr;
    CUDA_BLACKBOARD_CHECK_CUDA_ERROR(::cudaMallocAsync(reinterpret_cast<void**>(&raw_ptr), sizeof(T), stream));
    return CudaAsyncUniquePtr<T>(raw_ptr, CudaAsyncDeleter(stream));
}

/**
 * @brief 配列用 (make_unique_async<T[]>(count, stream))
 */
template <typename T>
typename std::enable_if<std::is_array<T>::value, CudaAsyncUniquePtr<T>>::type
make_unique_async(size_t count, cudaStream_t stream) {
    using ElementType = typename std::remove_extent<T>::type;
    ElementType* raw_ptr = nullptr;

    // 要素数 * 型サイズ で確保
    CUDA_BLACKBOARD_CHECK_CUDA_ERROR(::cudaMallocAsync(reinterpret_cast<void**>(&raw_ptr), sizeof(ElementType) * count, stream));
    return CudaAsyncUniquePtr<T>(raw_ptr, CudaAsyncDeleter(stream));
}

// --- 使用例 ---
/*
int main() {
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    try {
        // 1. 単一オブジェクトの確保
        auto d_single = make_unique_async<float>(stream);

        // 2. 配列の確保 (例: float[100])
        size_t n = 100;
        auto d_array = make_unique_async<float[]>(n, stream);

        // d_array[5] = 1.0f; // ホストからのアクセスは不可 (Device Memoryのため)

    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
    }

    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    return 0;
}
*/

struct HostDeleter
{
  void operator()(void * p) const {
    if (p) {
      CUDA_BLACKBOARD_CHECK_CUDA_ERROR(::cudaFreeHost(p));
    }
  }
};

template <typename T>
using HostUniquePtr = std::unique_ptr<T, HostDeleter>;

template <typename T>
typename std::enable_if_t<std::is_array<T>::value, HostUniquePtr<T>> make_host_unique(
  const std::size_t n)
{
  using U = typename std::remove_extent_t<T>;
  U * p;
  CUDA_BLACKBOARD_CHECK_CUDA_ERROR(::cudaMallocHost(reinterpret_cast<void **>(&p), sizeof(U) * n));
  return HostUniquePtr<T>{p};
}

template <typename T>
HostUniquePtr<T> make_host_unique()
{
  T * p;
  CUDA_BLACKBOARD_CHECK_CUDA_ERROR(::cudaMallocHost(reinterpret_cast<void **>(&p), sizeof(T)));
  return HostUniquePtr<T>{p};
}
}  // namespace cuda_blackboard

#endif  // CUDA_BLACKBOARD__CUDA_UNIQUE_PTR_HPP_
