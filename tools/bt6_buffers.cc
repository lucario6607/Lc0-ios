// Extract the calibrated BT6 buffers with Kovax's native lc0ex loader.
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

#include "neural/backends/lc0ex-cuda/bt6_native_buffers.h"

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: bt6_buffers net.pb output policy-head value-head\n";
    return 1;
  }
  try {
    using namespace lczero::lc0ex;
    pblczero::Net net;
    {
      std::ifstream input(argv[1], std::ios::binary);
      if (!input) throw std::runtime_error("Cannot open the uncompressed net");
      input.seekg(0, std::ios::end);
      std::string bytes(input.tellg(), '\0');
      input.seekg(0);
      if (!input.read(bytes.data(), bytes.size())) {
        throw std::runtime_error("Cannot read the uncompressed net");
      }
      net.ParseFromString(bytes);
    }
    if (!IsNativeBt6(net)) throw std::runtime_error("Expected a native BT6 net");
    const auto& fmt = net.format().network_format().bt6();
    if (!fmt.prenorm() || fmt.edge_channel_size() != 34 ||
        fmt.kv_heads() != fmt.heads() || fmt.edge_gate_scale() != 2 ||
        fmt.output_gate_scale() != 2) {
      throw std::runtime_error("Unsupported BT6 network configuration");
    }
    Bt6ServeOptions options;
    options.policy = {{argv[3], 1.0}};
    options.value_head = argv[4];
    options.int8 = true;
    auto buffers = BuildBt6Buffers(net, options);
    std::ofstream out(argv[2], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.precision(9);
    out << fmt.norm_epsilon() << ' ' << fmt.triplet_path() << '\n';
    for (const auto& [name, buffer] : buffers) {
      out << name << ' ' << buffer.data_type << ' ' << buffer.shape.size();
      for (const auto dim : buffer.shape) out << ' ' << dim;
      out << ' ' << buffer.bytes.size() << '\n';
      out.write(reinterpret_cast<const char*>(buffer.bytes.data()), buffer.bytes.size());
    }
    out.close();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
