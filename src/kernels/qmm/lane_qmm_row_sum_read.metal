    float row_sum[TMR];
    for (int t = 0; t < TMR; t++) {
      const int xm = rb + t * 16 + (lane >> 1);
      row_sum[t] = xm < M ? XS[size_t(xm) * KG + g] : 0.0f;
    }
