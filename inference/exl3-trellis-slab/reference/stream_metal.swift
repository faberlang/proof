import Foundation
import Metal

// Minimal Apple Silicon Metal STREAM Copy anchor (c[i] = a[i], float4 vectorized)
// Build: swiftc -O stream_metal.swift -o /tmp/stream_metal
// Run:   /tmp/stream_metal

let shaderSrc = """
#include <metal_stdlib>
using namespace metal;
kernel void stream_copy(
    device const float4* a [[buffer(0)]],
    device float4* c [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    c[gid] = a[gid];
}
"""

guard let device = MTLCreateSystemDefaultDevice(),
      let queue = device.makeCommandQueue() else {
    fputs("No Metal device\n", stderr)
    exit(1)
}
let lib = try device.makeLibrary(source: shaderSrc, options: nil)
let fn = lib.makeFunction(name: "stream_copy")!
let pipe = try device.makeComputePipelineState(function: fn)

print("Metal Device: \(device.name)")
for mb in [128, 256, 512] {
    let bytes = mb * 1024 * 1024
    let countVec4 = bytes / 16
    guard let bufA = device.makeBuffer(length: bytes, options: .storageModePrivate),
          let bufC = device.makeBuffer(length: bytes, options: .storageModePrivate) else {
        continue
    }
    let tg = MTLSize(width: 256, height: 1, depth: 1)
    let grid = MTLSize(width: countVec4, height: 1, depth: 1)

    // Warmup
    for _ in 0..<5 {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipe)
        enc.setBuffer(bufA, offset: 0, index: 0)
        enc.setBuffer(bufC, offset: 0, index: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }

    var samples: [Double] = []
    for _ in 0..<7 {
        let iters = 20
        let t0 = CFAbsoluteTimeGetCurrent()
        var gpuSum = 0.0
        for _ in 0..<iters {
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pipe)
            enc.setBuffer(bufA, offset: 0, index: 0)
            enc.setBuffer(bufC, offset: 0, index: 1)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            gpuSum += (cb.gpuEndTime - cb.gpuStartTime)
        }
        let wall = (CFAbsoluteTimeGetCurrent() - t0) / Double(iters)
        let dt = gpuSum > 0 ? (gpuSum / Double(iters)) : wall
        let gbs = (Double(bytes) * 2.0 / dt) / 1e9
        samples.append(gbs)
    }
    samples.sort()
    let med = samples[samples.count / 2]
    print(String(format: "  STREAM Copy (%3d MB x 2): median=%6.1f GB/s [%.1f..%.1f]", mb, med, samples.first!, samples.last!))
}
