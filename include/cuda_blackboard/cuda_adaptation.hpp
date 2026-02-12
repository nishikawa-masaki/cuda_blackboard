
#pragma once

#include "cuda_blackboard/cuda_image.hpp"
#include "cuda_blackboard/cuda_pointcloud2.hpp"

#include <rclcpp/rclcpp.hpp>
#include <rclcpp/type_adapter.hpp>

#include <cuda_runtime_api.h>

template <>
struct rclcpp::TypeAdapter<cuda_blackboard::CudaImage, sensor_msgs::msg::Image>
{
  using is_specialized = std::true_type;
  using custom_type = cuda_blackboard::CudaImage;
  using ros_message_type = sensor_msgs::msg::Image;

  static void convert_to_ros_message(const custom_type & source, ros_message_type & destination)
  {
    destination.header = source.header;
    destination.encoding = source.encoding;
    destination.height = source.height;
    destination.width = source.width;
    destination.step = source.step;
    destination.is_bigendian = source.is_bigendian;

    RCLCPP_DEBUG(rclcpp::get_logger("CudaImage"), "Converting to ROS message");
    destination.data.resize(source.height * source.step * sizeof(uint8_t));
    // Just to see if it is possible to remove cudaMemcpy() completely.
    cudaMemcpyAsync(
      destination.data.data(), source.data.get(), source.height * source.step * sizeof(uint8_t),
      cudaMemcpyDeviceToHost, cudaStreamPerThread);
    cudaStreamSynchronize(cudaStreamPerThread);
  }

// Not used?
#if 0
  static void convert_to_custom(const ros_message_type & source, custom_type & destination)
  {
    destination.header = source.header;
    destination.encoding = source.encoding;
    destination.height = source.height;
    destination.width = source.width;
    destination.step = source.step;
    destination.is_bigendian = source.is_bigendian;

    // Just to see if it is possible to remove cudaMalloc() and cudaMemcpy() completely.
    cudaMallocAsync(
      reinterpret_cast<void **>(&destination.data), source.height * source.step * sizeof(uint8_t), cudaStreamPerThread);
    cudaMemcpyAsync(
      destination.data.get(), source.data.data(), source.height * source.step * sizeof(uint8_t),
      cudaMemcpyHostToDevice, cudaStreamPerThread);
    cudaStreamSynchronize(cudaStreamPerThread);
  }
#endif  // 0
};

template <>
struct rclcpp::TypeAdapter<cuda_blackboard::CudaPointCloud2, sensor_msgs::msg::PointCloud2>
{
  using is_specialized = std::true_type;
  using custom_type = cuda_blackboard::CudaPointCloud2;
  using ros_message_type = sensor_msgs::msg::PointCloud2;

  static void convert_to_ros_message(const custom_type & source, ros_message_type & destination)
  {
    destination.header = source.header;
    destination.height = source.height;
    destination.width = source.width;
    destination.fields = source.fields;
    destination.is_bigendian = source.is_bigendian;
    destination.point_step = source.point_step;
    destination.row_step = source.row_step;
    destination.is_dense = source.is_dense;

    destination.data.resize(source.height * source.width * source.point_step);
    // Just to see if it is possible to remove cudaMemcpy() completely.
    cudaMemcpyAsync(
      destination.data.data(), source.data.get(),
      source.height * source.width * source.point_step * sizeof(uint8_t),
      cudaMemcpyDeviceToHost, cudaStreamPerThread);
    cudaStreamSynchronize(cudaStreamPerThread);
  }

// Not used?
#if 0
  static void convert_to_custom(const ros_message_type & source, custom_type & destination)
  {
    destination.header = source.header;
    destination.height = source.height;
    destination.width = source.width;
    destination.fields = source.fields;
    destination.is_bigendian = source.is_bigendian;
    destination.point_step = source.point_step;
    destination.row_step = source.row_step;
    destination.is_dense = source.is_dense;

    RCLCPP_DEBUG(rclcpp::get_logger("CudaPointCloud2"), "Converting from ROS message");
    // Just to see if it is possible to remove cudaMalloc() and cudaMemcpy() completely.
    cudaMallocAsync(
      reinterpret_cast<void **>(&destination.data),
      source.height * source.width * source.point_step * sizeof(uint8_t), cudaStreamPerThread);
    cudaMemcpyAsync(
      destination.data.get(), source.data.data(),
      source.height * source.width * source.point_step * sizeof(uint8_t),
      cudaMemcpyHostToDevice, cudaStreamPerThread);
  }
#endif  // 0
};

RCLCPP_USING_CUSTOM_TYPE_AS_ROS_MESSAGE_TYPE(cuda_blackboard::CudaImage, sensor_msgs::msg::Image);

RCLCPP_USING_CUSTOM_TYPE_AS_ROS_MESSAGE_TYPE(
  cuda_blackboard::CudaPointCloud2, sensor_msgs::msg::PointCloud2);
