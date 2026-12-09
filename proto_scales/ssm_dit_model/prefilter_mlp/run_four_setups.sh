#!/bin/zsh
# The four training setups for SSP126 (all scenarios / SSPs only, SSP126 held
# out / in training), in parallel. Run from the repo root:
#   zsh proto_scales/ssm_dit_model/prefilter_mlp/run_four_setups.sh [suffix] [models...]
suffix=${1:-_tf}; shift
models=($@); (( $#models )) || models=(mlp mlp_cum transformer transformer_cum)
dir=proto_scales/ssm_dit_model/prefilter_mlp
IDEAL=(esm-1pct-brch-1000pgc-from-025 esm-1pct-brch-750pgc-from-025 esm-1pct-brch-2000pgc-from-025
       abrupt-4xco2 flat10-cdr-from-025 flat10-zec-from-025 flat10-from-025)
run() {   # tag, extra args...
  local tag=$1; shift
  python -m proto_scales.ssm_dit_model.prefilter_mlp.run_prefilter_mlp --test ssp126 \
    --models $models --threads 2 --tag $tag "$@" > $dir/$tag.log 2>&1
  echo "$tag exit $?"
}
run ho_ssp126$suffix &
run in_ssp126$suffix --add_data ssp126 &
run ho_ssp126_ssponly$suffix --rm_data $IDEAL &
run in_ssp126_ssponly$suffix --add_data ssp126 --rm_data $IDEAL &
wait
