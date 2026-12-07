#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t packed_weights_addr = get_arg_val<uint32_t>(0);
    const uint32_t act_addr            = get_arg_val<uint32_t>(1);
    const uint32_t K_tiles             = get_arg_val<uint32_t>(2);
    const uint32_t core_n_tiles        = get_arg_val<uint32_t>(3);
    const uint32_t start_n_tile        = get_arg_val<uint32_t>(4);

    // Аргументы NoC Multicast
    const uint32_t is_sender           = get_arg_val<uint32_t>(5);
    const uint32_t sender_phys_x       = get_arg_val<uint32_t>(6);
    const uint32_t sender_phys_y       = get_arg_val<uint32_t>(7);
    const uint32_t mcast_start_phys_x  = get_arg_val<uint32_t>(8);
    const uint32_t mcast_start_phys_y  = get_arg_val<uint32_t>(9);
    const uint32_t mcast_end_phys_x    = get_arg_val<uint32_t>(10);
    const uint32_t mcast_end_phys_y    = get_arg_val<uint32_t>(11);
    const uint32_t num_mcast_dests     = get_arg_val<uint32_t>(12);  // Всего ядер в прямоугольнике (включая sender)

    uint32_t sem_ready_addr = get_semaphore(get_arg_val<uint32_t>(13));
    uint32_t sem_valid_addr = get_semaphore(get_arg_val<uint32_t>(14));

    constexpr uint32_t cb_packed = tt::CBIndex::c_0;
    constexpr uint32_t cb_act    = tt::CBIndex::c_1;

    constexpr uint32_t packed_tile_bytes = 4096;
    constexpr uint32_t act_tile_bytes    = 1024;
    constexpr uint32_t trits_per_word    = 16;
    constexpr uint32_t batch_size        = 4;
    constexpr uint32_t batch_bytes       = batch_size * act_tile_bytes;

    const uint32_t num_k_blocks        = K_tiles / trits_per_word;
    const uint32_t total_weight_blocks = core_n_tiles * num_k_blocks;
    const uint32_t start_weight_block  = start_n_tile * num_k_blocks;

    constexpr auto weights_args = TensorAccessorArgs<0>();
    const auto weights_gen = TensorAccessor(weights_args, packed_weights_addr, packed_tile_bytes);

    constexpr auto act_args = TensorAccessorArgs<weights_args.next_compile_time_args_offset()>();
    const auto act_gen = TensorAccessor(act_args, act_addr, act_tile_bytes);

    // 1. Читаем уникальные сжатые веса своего ядра из DRAM (если core_n_tiles > 0)
    for (uint32_t wb = 0; wb < total_weight_blocks; ++wb) {
        cb_reserve_back(cb_packed, 1);
        uint32_t l1_weights_addr = get_write_ptr(cb_packed);
        noc_async_read(weights_gen.get_noc_addr(start_weight_block + wb), l1_weights_addr, packed_tile_bytes);
        noc_async_read_barrier();
        cb_push_back(cb_packed, 1);
    }

    // 2. Передача вектора активаций [1 x K] через NoC Multicast
    volatile tt_l1_ptr uint32_t* sem_ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready_addr);
    volatile tt_l1_ptr uint32_t* sem_valid_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_valid_addr);

    uint64_t sender_ready_noc_addr = get_noc_addr(sender_phys_x, sender_phys_y, sem_ready_addr);
    uint64_t mcast_valid_noc_addr  = get_noc_multicast_addr(
        mcast_start_phys_x, mcast_start_phys_y, mcast_end_phys_x, mcast_end_phys_y, sem_valid_addr);

    for (uint32_t k = 0; k < K_tiles; k += batch_size) {
        cb_reserve_back(cb_act, batch_size);
        uint32_t l1_act_addr = get_write_ptr(cb_act);

        noc_semaphore_set(sem_valid_ptr, INVALID);
        noc_semaphore_inc(sender_ready_noc_addr, 1);

        if (is_sender) {
            noc_semaphore_wait(sem_ready_ptr, num_mcast_dests);
            noc_semaphore_set(sem_ready_ptr, 0);
            for (uint32_t j = 0; j < batch_size; ++j) {
                noc_async_read(act_gen.get_noc_addr(k + j), l1_act_addr + j * act_tile_bytes, act_tile_bytes);
            }
            noc_async_read_barrier();
            uint64_t mcast_data_noc_addr = get_noc_multicast_addr(
                mcast_start_phys_x, mcast_start_phys_y, mcast_end_phys_x, mcast_end_phys_y, l1_act_addr);
            noc_async_write_multicast_loopback_src(
                l1_act_addr, mcast_data_noc_addr, batch_bytes, num_mcast_dests);
            noc_async_write_barrier();
            noc_semaphore_set(sem_valid_ptr, VALID);
            // num_dests excludes self (already set locally above)
            noc_semaphore_set_multicast(sem_valid_addr, mcast_valid_noc_addr, num_mcast_dests - 1);
        } else {
            noc_semaphore_wait(sem_valid_ptr, VALID);
        }

        if (core_n_tiles > 0) {
            cb_push_back(cb_act, batch_size);
        } else {
            cb_push_back(cb_act, batch_size);
            cb_wait_front(cb_act, batch_size);
            cb_pop_front(cb_act, batch_size);
        }
    }
}
