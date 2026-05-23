#include <riscv_vector.h>

void matmul(float *A, float *B, float *C, int M, int K, int N) {
    int BK = 8; // 針對 K 維度分塊 (Block K)，每次只處理 8 列
    
    for (int z0 = 0; z0 < K; z0 += BK) {
        int z_end = (z0 + BK < K) ? z0 + BK : K; // 邊界處理
        
        for (int x = 0; x < M; x++) {
            for (size_t y = 0, vl; y < N; y += vl) {
                vl = __riscv_vsetvl_e32m8(N - y);
                
                vfloat32m8_t vc;
                // 神級技巧：如果是第一塊，直接在暫存器設為 0；否則才從記憶體載入 C
                if (z0 == 0) {
                    vc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
                } else {
                    vc = __riscv_vle32_v_f32m8(&C[x * N + y], vl);
                }
                
                int z = z0;
                // 迴圈展開 4 次，大幅壓低 Instruction Cycles
                for (; z <= z_end - 4; z += 4) {
                    vfloat32m8_t vb0 = __riscv_vle32_v_f32m8(&B[(z+0) * N + y], vl);
                    vc = __riscv_vfmacc_vf_f32m8(vc, A[x * K + z+0], vb0, vl);
                    
                    vfloat32m8_t vb1 = __riscv_vle32_v_f32m8(&B[(z+1) * N + y], vl);
                    vc = __riscv_vfmacc_vf_f32m8(vc, A[x * K + z+1], vb1, vl);
                    
                    vfloat32m8_t vb2 = __riscv_vle32_v_f32m8(&B[(z+2) * N + y], vl);
                    vc = __riscv_vfmacc_vf_f32m8(vc, A[x * K + z+2], vb2, vl);
                    
                    vfloat32m8_t vb3 = __riscv_vle32_v_f32m8(&B[(z+3) * N + y], vl);
                    vc = __riscv_vfmacc_vf_f32m8(vc, A[x * K + z+3], vb3, vl);
                }
                
                // 處理不滿 4 次的剩餘 z
                for (; z < z_end; z++) {
                    vfloat32m8_t vb = __riscv_vle32_v_f32m8(&B[z * N + y], vl);
                    vc = __riscv_vfmacc_vf_f32m8(vc, A[x * K + z], vb, vl);
                }
                
                // 算完寫回記憶體
                __riscv_vse32_v_f32m8(&C[x * N + y], vc, vl);
            }
        }
    }
}