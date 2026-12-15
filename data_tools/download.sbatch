#!/bin/bash
#SBATCH -p kempner_cpu
#SBATCH -A kempner_ydu_lab
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 0-12:00
#SBATCH -J adc-download
#SBATCH -o /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/logs/%x-%j.out
# Public datasets only. SSH 2020a (IGE THREDDS mirror) and ERA5 1.5 deg hourly t2m 2000-2021 (WeatherBench2).
R=/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/data
U=https://ige-meom-opendap.univ-grenoble-alpes.fr/thredds/fileServer/meomopendap/extract/MEOM/OCEAN_DATA_CHALLENGES/2020a_SSH_mapping_NATL60
(cd $R/ssh2020a && for f in dc_obs.tar.gz dc_ref.tar.gz; do curl -sf -C - --retry 5 -o $f $U/$f && echo "got $f" && tar --touch -xzf $f && echo "extracted $f"; done) &
B=https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-1h-240x121_equiangular_with_poles_conservative.zarr
S=$R/era5_1h/store
for v in latitude longitude land_sea_mask time; do
  mkdir -p $S/$v; curl -sf -o $S/$v/.zarray $B/$v/.zarray; curl -sf -o $S/$v/.zattrs $B/$v/.zattrs
  for k in 0 0.0; do curl -sf -o $S/$v/$k $B/$v/$k || rm -f $S/$v/$k; done
done
mkdir -p $S/2m_temperature; curl -sf -o $S/2m_temperature/.zarray $B/2m_temperature/.zarray; curl -sf -o $S/2m_temperature/.zattrs $B/2m_temperature/.zattrs
cd $S/2m_temperature && seq 7487 11506 | xargs -P 6 -I{} sh -c "[ -s {}.0.0 ] || curl -sf --retry 5 -o {}.0.0 $B/2m_temperature/{}.0.0"
echo "era5 chunks: $(ls | wc -l)"
wait
echo done
