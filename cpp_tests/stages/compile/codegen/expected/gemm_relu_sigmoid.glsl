#version 450

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Buffer0 {
  float A[];
};
layout(set = 0, binding = 1, std430) restrict readonly buffer Buffer1 {
  float B[];
};
layout(set = 0, binding = 2, std430) restrict readonly buffer Buffer2 {
  float C[];
};
layout(set = 0, binding = 3, std430) restrict writeonly buffer Buffer3 {
  float out_data[];
};

layout(push_constant) uniform PushConstants {
  uint M;
  uint N;
  uint K;
};

const float alpha = 1.0;
const float beta = 1.0;

void main() {
  uint m = gl_GlobalInvocationID.x;
  uint n = gl_GlobalInvocationID.y;

  if (m >= M || n >= N)
    return;

  float sum = 0.0;
  for (uint k = 0; k < K; k++) {
    sum += A[m * K + k] * B[n * K + k];
  }

  float accumulator = alpha * sum + beta * C[n];

  // Fused epilogues and the store to the output buffer.
  float tmp_0 = max(0.0, accumulator);
  float tmp_1 = 1.0 / (1.0 + exp(-(tmp_0)));
  out_data[((m * N) + n)] = tmp_1;
}
