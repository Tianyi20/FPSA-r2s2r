# Function-Preserving Data Generation for Zero-Shot Real-to-Sim-to-Real Manipulation

Official implementation of **Function-Preserving Data Generation for Zero-Shot Real-to-Sim-to-Real Manipulation**.

We propose a function-preserving Real2Sim2Real framework that generates geometrically diverse and physically valid synthetic demonstrations for contact-rich manipulation, enabling zero-shot real-world deployment without real-world fine-tuning.

🌐 Project Page: https://fpsa-r2s2r.github.io/

## 🚧 Coming Soon

The code, assets, and documentation are currently being prepared for public release.

**Stay tuned! ⭐**


Collect data with multi-processing.
```
python MP_collectdata.py sim_world/Config_Assembly.yaml --num-episodes 3000
```

```
python MP_replaydata.py \
    --data_root /mnt/storage/FPSA_data/Assembly/20260920_200322 \
    --out_path ./data/DP_data/Assembly/FPSA_Assembly.zarr
```

```
python collect_dataset.py \
    --data_root /mnt/storage/FPSA_data/Assembly/20260920_200322 \
    --out_path ./data/DP_data/Assembly/FPSA_Assembly.zarr \
    --no-use_eye_in_hand
    --num_workers 8
```



