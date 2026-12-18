#include <vector>
#include <cstdint>
// Input rows are in stable per-category score order. All GT in this view are
// eligible. Native area-all protocol, no crowd flags in the historical cohorts.
extern "C" void match_all(int nd, int ng, const double* iou, const double* thresholds, int8_t* output) {
    for (int t=0; t<10; ++t) {
        std::vector<bool> used(ng,false);
        for (int d=0; d<nd; ++d) {
            int best=-1;
            double limit=thresholds[t];
            for (int j=0; j<ng; ++j) {
                double v=iou[d*ng+j];
                if (!used[j] && v>=limit) { best=j; limit=v; }
            }
            output[t*nd+d]=best>=0;
            if (best>=0) used[best]=true;
        }
    }
}
