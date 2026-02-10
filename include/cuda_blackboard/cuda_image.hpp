

#pragma once

#include "cuda_blackboard/cuda_unique_ptr.hpp"

#include <sensor_msgs/msg/image.hpp>

#include <memory>

#include <mutex>

namespace cuda_blackboard
{

class CudaImage : public sensor_msgs::msg::Image
{
public:
  using ros_type = sensor_msgs::msg::Image;
  using SharedPtr =
    std::shared_ptr<CudaImage>;
  using ConstSharedPtr =
    std::shared_ptr<CudaImage const>;

  template<typename Deleter = std::default_delete<
      CudaImage>>
  using UniquePtrWithDeleter =
    std::unique_ptr<CudaImage, Deleter>;

  using UniquePtr = UniquePtrWithDeleter<>;

  template<typename Deleter = std::default_delete<
      CudaImage>>
  using ConstUniquePtrWithDeleter =
    std::unique_ptr<CudaImage const, Deleter>;
  using ConstUniquePtr = ConstUniquePtrWithDeleter<>;
 
  CudaImage();
  CudaImage(const CudaImage & image);  // This is needed for ROS compliance
  CudaImage & operator=(const CudaImage &) = delete;
  CudaImage(CudaImage && image);
  CudaImage & operator=(CudaImage &&);
  CudaImage(const sensor_msgs::msg::Image & source);

  ~CudaImage();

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
