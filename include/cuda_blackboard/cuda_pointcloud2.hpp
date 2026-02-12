
#pragma once

#include "cuda_blackboard/cuda_unique_ptr.hpp"

#include <sensor_msgs/msg/point_cloud2.hpp>

#include <memory>

#include <mutex>

namespace cuda_blackboard
{

class CudaPointCloud2 : public sensor_msgs::msg::PointCloud2
{
public:
  using ros_type = sensor_msgs::msg::PointCloud2;
  using SharedPtr =
    std::shared_ptr<CudaPointCloud2>;
  using ConstSharedPtr =
    std::shared_ptr<CudaPointCloud2 const>;

  template<typename Deleter = std::default_delete<
      CudaPointCloud2>>
  using UniquePtrWithDeleter =
    std::unique_ptr<CudaPointCloud2, Deleter>;

  using UniquePtr = UniquePtrWithDeleter<>;

  template<typename Deleter = std::default_delete<
      CudaPointCloud2>>
  using ConstUniquePtrWithDeleter =
    std::unique_ptr<CudaPointCloud2 const, Deleter>;
  using ConstUniquePtr = ConstUniquePtrWithDeleter<>;

  CudaPointCloud2();
  CudaPointCloud2(const CudaPointCloud2 & pointcloud);  // This is needed for ROS compliance
  CudaPointCloud2 & operator=(const CudaPointCloud2 &) = delete;

  CudaPointCloud2(CudaPointCloud2 && pointcloud);
  CudaPointCloud2 & operator=(CudaPointCloud2 &&);
  CudaPointCloud2(const sensor_msgs::msg::PointCloud2 & source);

  ~CudaPointCloud2();

  const std::shared_ptr<CUstream_st> getStream() const { return local_stream; }

  CudaAsyncUniquePtr<std::uint8_t[]> data;
private:
  void initializeCudaStream();
  void finalizeCudaStream();
  void * getPinnedStagingBuffer(size_t required_size);

  // The reference shared among all instances.
  // "thread_local" because it is not a good idea to share a CUDA stream among multiple CPU threads.
  // "thread_local" is implicitly static.
  static thread_local std::shared_ptr<CUstream_st> shared_stream;
  // Each CPU thread should have its own staging buffer.
  // Only 1 GPU stream can use an instance at a time.
  static thread_local void * pinned_buffer;
  static thread_local size_t pinned_buffer_size;
  // Local reference to the stream for this instance.
  std::shared_ptr<CUstream_st> local_stream{nullptr};
  static std::mutex& get_mutex() {
    static std::mutex mtx;
    return mtx;
  }
};

}  // namespace cuda_blackboard
