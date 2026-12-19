import { describe, expect, it, vi } from "vitest"
import { BufferManager } from "@tensorflow/tfjs-backend-webgpu/dist/buffer_manager"
import { trimBuffers } from "./free-gpu-buffers"

const USAGE = 128

function createManager() {
  const createBuffer = vi.fn(({ size, usage }: GPUBufferDescriptor) => ({
    size,
    usage,
    destroy: vi.fn(),
  }))
  const manager = new BufferManager({ createBuffer } as unknown as GPUDevice)
  return { manager, trim: (max: number) => trimBuffers(manager as never, max) }
}

describe("trimBuffers", () => {
  it("destroys only unused buffers and only above the limit", () => {
    const { manager, trim } = createManager()
    const [a, b, used] = [100, 200, 300].map((size) => manager.acquireBuffer(size, USAGE))
    manager.releaseBuffer(a)
    manager.releaseBuffer(b)
    trim(300)
    expect(a.destroy).not.toHaveBeenCalled()
    trim(299)
    expect(a.destroy).toHaveBeenCalledOnce()
    expect(b.destroy).toHaveBeenCalledOnce()
    expect(used.destroy).not.toHaveBeenCalled()
    expect(manager.getNumFreeBuffers()).toBe(0)
    expect(manager.getNumUsedBuffers()).toBe(1)
    expect([manager.numBytesUsed, manager.numBytesAllocated]).toEqual([300, 300])
  })

  it("leaves a working manager", () => {
    const { manager, trim } = createManager()
    const used = manager.acquireBuffer(100, USAGE)
    manager.releaseBuffer(manager.acquireBuffer(100, USAGE))
    trim(0)
    manager.releaseBuffer(used)
    expect(manager.acquireBuffer(100, USAGE)).toBe(used) // used again, not the destroyed one
    expect(manager.numBytesAllocated).toBe(100)
  })
})
