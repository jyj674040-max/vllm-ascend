#pragma once
#include <stdint.h>
struct Args {
    uint8_t *x,*ids,*context,*plan,*expanded,*assist,*counts,*ep,*workspace,*mapped,*cycles,*mask;
    int rank, rows, capacity, mode, windowBytes, blocks;
};
extern "C" void dispatch_run(void*,Args);
