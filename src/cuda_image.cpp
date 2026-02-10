
#include "cuda_blackboard/cuda_image.hpp"

#include <rclcpp/rclcpp.hpp>

#include <cuda_runtime_api.h>

#include <nvtx3/nvToolsExt.h>

#include <cstring>

namespace cuda_blackboard
{

CudaImage::CudaImage()
{
  initializeCudaStream();
}

CudaImage::CudaImage(CudaImage && source)
{
  initializeCudaStream();
  header = source.header;
  encoding = source.encoding;
  height = source.height;
  width = source.width;
  step = source.step;
  is_bigendian = source.is_bigendian;
  data = std::move(source.data);

  source.data = nullptr;
}

CudaImage & CudaImage::operator=(CudaImage && other)
{
  // This is not a constructor. No need to call initializeCudaStream() here.
  if (this != &other) {
    header = other.header;
    encoding = other.encoding;
    height = other.height;
    width = other.width;
    step = other.step;
    is_bigendian = other.is_bigendian;
    data = std::move(other.data);

    other.data = nullptr;
  }

  return *this;
}

CudaImage::CudaImage(const CudaImage & image) : sensor_msgs::msg::Image(image)
{
  initializeCudaStream();
  RCLCPP_WARN(
    rclcpp::get_logger("CudaImage"),
    "CudaImage copy constructor called. This should be avoided and is most likely a design error.");

  nvtxRangePushA("CudaImage: DtoD");
  data = make_unique_async<uint8_t[]>(image.height * image.step * sizeof(uint8_t), local_stream.get());
  cudaMemcpyAsync(
    data.get(), image.data.get(), image.height * image.step * sizeof(uint8_t), cudaMemcpyDeviceToDevice, local_stream.get());
  cudaStreamSynchronize(local_stream.get());
  nvtxRangePop();
}

CudaImage::CudaImage(const sensor_msgs::msg::Image & source)
{
  initializeCudaStream();
  header = source.header;
  encoding = source.encoding;
  height = source.height;
  width = source.width;
  step = source.step;
  is_bigendian = source.is_bigendian;

  nvtxRangePushA("CudaImage: HtoD");
  size_t data_size = source.height * source.step * sizeof(uint8_t);
  data = make_unique_async<uint8_t[]>(data_size, local_stream.get());
  void * staging = getPinnedStagingBuffer(data_size);
  cudaError error;
  if (staging) {
    nvtxRangePushA("CPU memcpy");
    std::memcpy(staging, source.data.data(), data_size);
    nvtxRangePop();
    nvtxRangePushA("CUDA memcpy");
    error = cudaMemcpyAsync(
      data.get(), staging, data_size, cudaMemcpyHostToDevice, local_stream.get());
    nvtxRangePop();
  } else {
    error = cudaMemcpyAsync(
    data.get(), source.data.data(), data_size, cudaMemcpyHostToDevice, local_stream.get());
  }
  nvtxRangePushA("Wait copying");
  cudaStreamSynchronize(local_stream.get());
  nvtxRangePop();
  nvtxRangePop();
}

CudaImage::~CudaImage()
{
  nvtxRangePushA("CudaImage:: destructor");
  // The stream must exist when the data is deleted.
  data.reset();
  // Make it sure that the memory for the data has been freed.
  cudaStreamSynchronize(local_stream.get());
  finalizeCudaStream();
  nvtxRangePop();
}

void CudaImage::initializeCudaStream()
{
  // Assumption:
  // CUDA has been initialized.

  // If this is the first instance, create a CUDA stream and share it with siblings.
  std::lock_guard<std::mutex> lock(get_mutex());
  if (shared_stream == nullptr) {
    cudaStream_t stream;
    cudaError_t result;
    result = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (result == cudaSuccess) {
      // Create shared_ptr with custom deleter.
      shared_stream = std::shared_ptr<CUstream_st>(stream, [](cudaStream_t s) {
(void)s;
        if (s) {
          cudaStreamDestroy(s);
        }
      });
    }
  }
  local_stream = shared_stream;
}

void CudaImage::finalizeCudaStream()
{
  std::lock_guard<std::mutex> lock(get_mutex());
  local_stream.reset();

  // Keep the stream until finish of the application
#if 0
  if ((shared_stream != nullptr) && (shared_stream.use_count() <= 1)) {
    // This is the last instance. Delete the final reference to the stream.
    shared_stream.reset();
  }
#endif  // 0
  // Free the staging buffer!!!
}

void* CudaImage::getPinnedStagingBuffer(size_t required_size)
{
  std::lock_guard<std::mutex> lock(get_mutex());
  if (pinned_buffer_size < required_size) {
    if (pinned_buffer) {
      cudaFreeHost(pinned_buffer);
    }
    cudaError_t result;
    result = cudaMallocHost(&pinned_buffer, required_size);
    if (result == cudaSuccess) {
      pinned_buffer_size = required_size;
    } else {
      pinned_buffer = nullptr;
      pinned_buffer_size = 0;
    }
  }
  return pinned_buffer;
}

thread_local std::shared_ptr<CUstream_st> CudaImage::shared_stream = nullptr;
thread_local void * CudaImage::pinned_buffer = nullptr;
thread_local size_t CudaImage::pinned_buffer_size = 0;

}  // namespace cuda_blackboard
