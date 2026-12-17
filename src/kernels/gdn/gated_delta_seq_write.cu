  for (int r = 0; r < rows; ++r) {
    auto t_state = state_seq + t * seq_stride_arr[0] + (n * Dv + dv0 + r) * Dk;
    for (int i = 0; i < n_per_t; ++i) t_state[col(i)] = static_cast<StT>(state[r][i]);
  }
