
#include "cuda_blackboard/cuda_image.hpp"

#include <rclcpp/rclcpp.hpp>

#include <cuda_runtime_api.h>

#include <nvtx3/nvToolsExt.h>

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
  data = make_unique_async<uint8_t[]>(source.height * source.step * sizeof(uint8_t), local_stream.get());
  cudaMemcpyAsync(
    data.get(), source.data.data(), source.height * source.step * sizeof(uint8_t),
    cudaMemcpyHostToDevice, local_stream.get());
  cudaStreamSynchronize(local_stream.get());
  nvtxRangePop();
}

CudaImage::~CudaImage()
{
  // The stream must exist when the data is deleted.
  data.reset();
  // Make it sure that the memory for the data has been freed.
  cudaStreamSynchronize(local_stream.get());
  finalizeCudaStream();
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
}

thread_local std::shared_ptr<CUstream_st> CudaImage::shared_stream = nullptr;

}  // namespace cuda_blackboard
