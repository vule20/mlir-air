//===- arm_outputs_after_first_inputs.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -split-input-file -airrt-to-npu %s | FileCheck %s
// RUN: air-opt -split-input-file -airrt-to-npu="arm-outputs-after-first-inputs=false" %s | FileCheck %s --check-prefix=OFF

// air-to-std arms every output ahead of the first input. The first task of
// each input channel (arm_a, arm_b) goes ahead of the outputs; the second task
// on arm_a ends the run, and every output is armed before it.
// CHECK-LABEL: aie.runtime_sequence @arm
// CHECK: %[[A0:.*]] = aiex.dma_configure_task_for @arm_a
// CHECK: aiex.dma_start_task(%[[A0]])
// CHECK-NEXT: %[[B0:.*]] = aiex.dma_configure_task_for @arm_b
// CHECK: aiex.dma_start_task(%[[B0]])
// CHECK-NEXT: %[[O0:.*]] = aiex.dma_configure_task_for @arm_out0
// CHECK: aiex.dma_start_task(%[[O0]])
// CHECK-NEXT: %[[O1:.*]] = aiex.dma_configure_task_for @arm_out1
// CHECK: aiex.dma_start_task(%[[O1]])
// CHECK-NEXT: %[[A1:.*]] = aiex.dma_configure_task_for @arm_a
// CHECK: aiex.dma_start_task(%[[A1]])
// CHECK-NEXT: aiex.dma_await_task(%[[O0]])
// CHECK-NEXT: aiex.dma_await_task(%[[O1]])
// OFF-LABEL: aie.runtime_sequence @arm
// OFF: aiex.dma_configure_task_for @arm_out0
// OFF: aiex.dma_configure_task_for @arm_out1
// OFF: aiex.dma_configure_task_for @arm_a
// OFF: aiex.dma_configure_task_for @arm_b
// OFF: aiex.dma_configure_task_for @arm_a
module {
  aie.device(npu2) {
    %t0 = aie.tile(0, 0)
    %t1 = aie.tile(1, 0)
    aie.shim_dma_allocation @arm_out0(%t0, S2MM, 0)
    aie.shim_dma_allocation @arm_out1(%t1, S2MM, 0)
    aie.shim_dma_allocation @arm_a(%t0, MM2S, 0)
    aie.shim_dma_allocation @arm_b(%t1, MM2S, 0)
  } {sym_name = "arm_seg"}
  airrt.module_metadata{}
  func.func @arm(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c4_i32 = arith.constant 4 : i32
    %c5_i32 = arith.constant 5 : i32
    %p = airrt.segment_load "arm_seg" : i64
    %0 = airrt.dma_memcpy_nd(%c4_i32, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @arm_out0} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %1 = airrt.dma_memcpy_nd(%c5_i32, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @arm_out1} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %2 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @arm_a} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %3 = airrt.dma_memcpy_nd(%c3_i32, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @arm_b} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %4 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @arm_a} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %0, %1, %2, %3, %4
    return
  }
}

// -----

// The output is awaited before any input is issued: the leading run is not
// followed by an input, so nothing moves.
// CHECK-LABEL: aie.runtime_sequence @await_first
// CHECK: %[[O:.*]] = aiex.dma_configure_task_for @await_first_out0
// CHECK: aiex.dma_start_task(%[[O]])
// CHECK-NEXT: aiex.dma_await_task(%[[O]])
// CHECK-NEXT: aiex.dma_configure_task_for @await_first_a
// CHECK: aiex.dma_configure_task_for @await_first_b
// OFF-LABEL: aie.runtime_sequence @await_first
// OFF: aiex.dma_configure_task_for @await_first_out0
// OFF: aiex.dma_await_task
// OFF: aiex.dma_configure_task_for @await_first_a
module {
  aie.device(npu2) {
    %t0 = aie.tile(0, 0)
    %t1 = aie.tile(1, 0)
    aie.shim_dma_allocation @await_first_out0(%t0, S2MM, 0)
    aie.shim_dma_allocation @await_first_out1(%t1, S2MM, 0)
    aie.shim_dma_allocation @await_first_a(%t0, MM2S, 0)
    aie.shim_dma_allocation @await_first_b(%t1, MM2S, 0)
  } {sym_name = "await_first_seg"}
  airrt.module_metadata{}
  func.func @await_first(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c4_i32 = arith.constant 4 : i32
    %c5_i32 = arith.constant 5 : i32
    %p = airrt.segment_load "await_first_seg" : i64
    %0 = airrt.dma_memcpy_nd(%c4_i32, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @await_first_out0} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %0
    %1 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @await_first_a} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %2 = airrt.dma_memcpy_nd(%c3_i32, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @await_first_b} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %1, %2
    return
  }
}

// -----

// One task per input channel: the outputs go right after the inputs, ahead
// of the first await.
// CHECK-LABEL: aie.runtime_sequence @inputs_only_first
// CHECK: aiex.dma_configure_task_for @inputs_only_first_a
// CHECK: aiex.dma_configure_task_for @inputs_only_first_b
// CHECK: %[[O0:.*]] = aiex.dma_configure_task_for @inputs_only_first_out0
// CHECK: %[[O1:.*]] = aiex.dma_configure_task_for @inputs_only_first_out1
// CHECK: aiex.dma_start_task(%[[O1]])
// CHECK-NEXT: aiex.dma_await_task(%[[O0]])
// OFF-LABEL: aie.runtime_sequence @inputs_only_first
// OFF: aiex.dma_configure_task_for @inputs_only_first_out0
// OFF: aiex.dma_configure_task_for @inputs_only_first_out1
// OFF: aiex.dma_configure_task_for @inputs_only_first_a
module {
  aie.device(npu2) {
    %t0 = aie.tile(0, 0)
    %t1 = aie.tile(1, 0)
    aie.shim_dma_allocation @inputs_only_first_out0(%t0, S2MM, 0)
    aie.shim_dma_allocation @inputs_only_first_out1(%t1, S2MM, 0)
    aie.shim_dma_allocation @inputs_only_first_a(%t0, MM2S, 0)
    aie.shim_dma_allocation @inputs_only_first_b(%t1, MM2S, 0)
  } {sym_name = "inputs_only_first_seg"}
  airrt.module_metadata{}
  func.func @inputs_only_first(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c4_i32 = arith.constant 4 : i32
    %c5_i32 = arith.constant 5 : i32
    %p = airrt.segment_load "inputs_only_first_seg" : i64
    %0 = airrt.dma_memcpy_nd(%c4_i32, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @inputs_only_first_out0} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %1 = airrt.dma_memcpy_nd(%c5_i32, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @inputs_only_first_out1} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %2 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @inputs_only_first_a} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %3 = airrt.dma_memcpy_nd(%c3_i32, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @inputs_only_first_b} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %0, %1, %2, %3
    return
  }
}
