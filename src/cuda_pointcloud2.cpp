
#include "cuda_blackboard/cuda_pointcloud2.hpp"

#include <rclcpp/rclcpp.hpp>

#include <cuda_runtime_api.h>

#include <nvtx3/nvToolsExt.h>

#include <cstring>

namespace cuda_blackboard
{

CudaPointCloud2::CudaPointCloud2()
{
  initializeCudaStream();
}

CudaPointCloud2::CudaPointCloud2(CudaPointCloud2 && source)
{
  initializeCudaStream();
  header = source.header;
  fields = source.fields;
  height = source.height;
  width = source.width;
  row_step = source.row_step;
  point_step = source.point_step;
  is_dense = source.is_dense;
  is_bigendian = source.is_bigendian;
  data = std::move(source.data);

  source.data = nullptr;
}

CudaPointCloud2 & CudaPointCloud2::operator=(CudaPointCloud2 && other)
{
  // This is not a constructor. No need to call initializeCudaStream() here.
  if (this != &other) {
    header = other.header;
    fields = other.fields;
    height = other.height;
    width = other.width;
    row_step = other.row_step;
    point_step = other.point_step;
    is_dense = other.is_dense;
    is_bigendian = other.is_bigendian;
    data = std::move(other.data);

    other.data = nullptr;
  }

  return *this;
}

CudaPointCloud2::CudaPointCloud2(const CudaPointCloud2 & pointcloud)
: sensor_msgs::msg::PointCloud2(pointcloud)
{
  initializeCudaStream();
  RCLCPP_WARN(
    rclcpp::get_logger("CudaPointCloud2"),
    "CudaPointCloud2 copy constructor called. This should be avoided and is most likely a design "
    "error.");

  nvtxRangePushA("PointCloud2: DtoD");
  data = make_unique_async<uint8_t[]>(pointcloud.height * pointcloud.width * pointcloud.point_step * sizeof(uint8_t), local_stream.get());
  cudaError_t error =
  cudaMemcpyAsync(
    data.get(), pointcloud.data.get(),
    pointcloud.height * pointcloud.width * pointcloud.point_step * sizeof(uint8_t),
    cudaMemcpyDeviceToDevice, local_stream.get());
  if (error != cudaSuccess) {
      std::cout << "CudaPointCloud2-1: " << "cudaMemcpyAsync: " << cudaGetErrorString(error) << std::endl;
      exit(-1);
  }
  // For safety, the stream is synchronized here.
  // It might be possible to remove this.
  error =
  cudaStreamSynchronize(local_stream.get());
  if (error != cudaSuccess) {
      std::cout << "CudaPointCloud2-1: " << "cudaStreamSynchronize: " << cudaGetErrorString(error) << std::endl;
      exit(-2);
  }
  nvtxRangePop();
}

CudaPointCloud2::CudaPointCloud2(const sensor_msgs::msg::PointCloud2 & source)
{
  initializeCudaStream();
  nvtxRangePushA("PointCloud2: HtoD");
  header = source.header;
  fields = source.fields;
  height = source.height;
  width = source.width;
  row_step = source.row_step;
  point_step = source.point_step;
  is_dense = source.is_dense;
  is_bigendian = source.is_bigendian;

  size_t data_size = source.height * source.width * source.point_step * sizeof(uint8_t);
  data = make_unique_async<uint8_t[]>(data_size, local_stream.get());
  void * staging = getPinnedStagingBuffer(data_size);
  cudaError_t error;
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
  if (error != cudaSuccess) {
      std::cout << "CudaPointCloud2-2: " << "cudaMemcpyAsync: " << cudaGetErrorString(error) << std::endl;
      exit(-3);
  }
  nvtxRangePushA("Wait copying");

  // For safety, the stream is synchronized here.
  // It might be possible to remove this.
  error =
  cudaStreamSynchronize(local_stream.get());
  nvtxRangePop();
  if (error != cudaSuccess) {
      std::cout << "CudaPointCloud2-2: " << "cudaStreamSynchronize: " << cudaGetErrorString(error) << std::endl;
      exit(-4);
  }
  nvtxRangePop();
}

CudaPointCloud2::~CudaPointCloud2()
{
  nvtxRangePushA("CudaPointCloud2:: destructor");
  // The stream must exist when the data is deleted.
  data.reset();
  // Make it sure that the memory for the data has been freed.
  cudaStreamSynchronize(local_stream.get());
  finalizeCudaStream();
  nvtxRangePop();
}

void CudaPointCloud2::initializeCudaStream()
{
  // Assumption:
  // CUDA has been initialized.

  // If this is the first instance on the CPU thread, create a CUDA stream and share it with siblings.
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
    else {
      std::cout << "CudaPointCloud2::initializeCudaStream: " << "cudaStreamCreate: " << cudaGetErrorString(result) << std::endl;
      exit(-5);
    }
  }
  local_stream = shared_stream;
}

void CudaPointCloud2::finalizeCudaStream()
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

void* CudaPointCloud2::getPinnedStagingBuffer(size_t required_size)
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

thread_local std::shared_ptr<CUstream_st> CudaPointCloud2::shared_stream = nullptr;
thread_local void * CudaPointCloud2::pinned_buffer = nullptr;
thread_local size_t CudaPointCloud2::pinned_buffer_size = 0;

}  // namespace cuda_blackboard
