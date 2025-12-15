import numpy as np
import matplotlib.pyplot as plt
import math
import time


# ============================================================
# 1. UTILITAS DASAR (LOGIKA CODE A)
# ============================================================


def manual_rgb_to_gray(img):
    """
    Konversi RGB ke Grayscale manual (Code A Logic).
    Rumus: Y = 0.299*R + 0.587*G + 0.114*B
    """
    h, w = img.shape[:2]
    gray = np.zeros((h, w), dtype=np.uint8)
   
    for i in range(h):
        for j in range(w):
            r = float(img[i, j, 0])
            g = float(img[i, j, 1])
            b = float(img[i, j, 2])
           
            val = (0.299 * r) + (0.587 * g) + (0.114 * b)
            gray[i, j] = int(val)
           
    return gray


def manual_padding(img, pad_size=1):
    """
    Padding manual (Zero Padding) - Code A Logic.
    """
    h, w = img.shape[:2]
    new_h = h + (2 * pad_size)
    new_w = w + (2 * pad_size)
   
    if img.ndim == 3:
        padded = np.zeros((new_h, new_w, 3), dtype=np.uint8)
        # Salin gambar asli ke tengah
        padded[pad_size:pad_size+h, pad_size:pad_size+w, :] = img
    else:
        padded = np.zeros((new_h, new_w), dtype=np.uint8)
        padded[pad_size:pad_size+h, pad_size:pad_size+w] = img
       
    return padded


# ============================================================
# 2. NOISE GENERATOR (LOGIKA CODE A)
# ============================================================


def manual_gaussian_noise(img, sigma):
    h, w = img.shape[:2]
    noisy = np.zeros_like(img, dtype=np.float32)
   
    # Bangkitkan matrix random normal (Gauss)
    noise_vals = np.random.normal(0, sigma*255, img.shape)
   
    channels = 3 if img.ndim == 3 else 1
   
    # Loop manual penambahan (Persis Code A)
    if channels == 3:
        for i in range(h):
            for j in range(w):
                for c in range(3):
                    val = float(img[i, j, c]) + noise_vals[i, j, c]
                    # Clipping manual
                    if val < 0: val = 0
                    if val > 255: val = 255
                    noisy[i, j, c] = val
    else:
        for i in range(h):
            for j in range(w):
                val = float(img[i, j]) + noise_vals[i, j]
                if val < 0: val = 0
                if val > 255: val = 255
                noisy[i, j] = val
               
    return noisy.astype(np.uint8)


def manual_salt_pepper(img, prob):
    noisy = img.copy()
    h, w = img.shape[:2]
    # Matrix probabilitas random
    rnd = np.random.rand(h, w)
   
    # Loop manual Code A
    if img.ndim == 3:
        for i in range(h):
            for j in range(w):
                if rnd[i, j] < prob:
                    noisy[i, j] = [0, 0, 0] # Pepper
                elif rnd[i, j] > (1 - prob):
                    noisy[i, j] = [255, 255, 255] # Salt
    else:
        for i in range(h):
            for j in range(w):
                if rnd[i, j] < prob:
                    noisy[i, j] = 0
                elif rnd[i, j] > (1 - prob):
                    noisy[i, j] = 255
    return noisy


# ============================================================
# 3. FILTERING (LOGIKA CODE A - PURE LOOP)
# ============================================================


def manual_filter_process(src, mode):
    h, w = src.shape[:2]
    padded = manual_padding(src, 1)
   
    if src.ndim == 3:
        result = np.zeros((h, w, 3), dtype=np.uint8)
        channels = 3
    else:
        result = np.zeros((h, w), dtype=np.uint8)
        channels = 1
        # Ubah dimensi sementara biar loop-nya sama
        padded = padded[:, :, np.newaxis]
        result = result[:, :, np.newaxis]


    # === CORE ALGORITHM (CODE A ORIGINAL) ===
    for c in range(channels):
        for i in range(h):
            for j in range(w):
                # Koordinat di padded (geser +1)
                pi, pj = i + 1, j + 1
               
                neighbors = []
                sum_val = 0.0
               
                # Loop Kernel Manual (3x3)
                for ki in range(-1, 2):
                    for kj in range(-1, 2):
                        pixel = padded[pi + ki, pj + kj, c]
                       
                        if mode == "mean":
                            sum_val += pixel
                        else:
                            neighbors.append(pixel)
               
                # Hitung Hasil
                final_val = 0
                if mode == "mean":
                    final_val = sum_val / 9.0
                elif mode == "median":
                    neighbors.sort()
                    final_val = neighbors[4]
                elif mode == "min":
                    neighbors.sort()
                    final_val = neighbors[0]
                elif mode == "max":
                    neighbors.sort()
                    final_val = neighbors[8]
               
                result[i, j, c] = int(final_val)


    if src.ndim == 2:
        return result[:, :, 0]
    return result


# ============================================================
# 4. MSE & PSNR MANUAL (LOOPING)
# ============================================================


def manual_metrics_calc(img1, img2):
    """
    Menghitung MSE dan PSNR dengan loop manual.
    """
    h, w = img1.shape[:2]
    channels = 3 if img1.ndim == 3 else 1
   
    total_diff_sq = 0.0
   
    # Loop Sigma (x, y) - Logic Code A
    if channels == 3:
        for i in range(h):
            for j in range(w):
                for c in range(3):
                    diff = float(img1[i, j, c]) - float(img2[i, j, c])
                    total_diff_sq += (diff * diff)
    else:
        for i in range(h):
            for j in range(w):
                diff = float(img1[i, j]) - float(img2[i, j])
                total_diff_sq += (diff * diff)
               
    total_pixels = h * w * channels
    mse = total_diff_sq / total_pixels
   
    # Rumus PSNR
    if mse == 0:
        psnr = 100.0
    else:
        psnr = 10 * math.log10((255**2) / mse)
       
    return mse, psnr


# ============================================================
# 5. DISPLAY & REPORTING
# ============================================================


def show_batch8(images, titles):
    plt.figure(figsize=(16, 8))
    for i in range(len(images)):
        plt.subplot(2, 4, i+1)
        if images[i].ndim == 2:
            plt.imshow(images[i], cmap='gray')
        else:
            plt.imshow(images[i])
        plt.title(titles[i], fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    plt.show()


def print_report(results):
    print("\n" + "="*60)
    print(f"{'NAMA':<30} | {'MSE':<10} | {'PSNR':<10}")
    print("="*60)
    for r in results:
        print(f"{r['name']:<30} | {r['mse']:<10.2f} | {r['psnr']:<10.2f}")
    print("="*60)


# ============================================================
# MAIN PROGRAM
# ============================================================


filename = "potrait.jpeg" # GANTI NAMA FILE DISINI
try:
    img_raw = plt.imread(filename)
except FileNotFoundError:
    print("File tidak ditemukan!")
    exit()


# Normalisasi Input
if img_raw.dtype == np.float32 or img_raw.dtype == np.float64:
    img_full = (img_raw * 255).astype(np.uint8)
else:
    img_full = img_raw.copy()
if img_full.shape[2] == 4: img_full = img_full[:, :, :3]


# --- TIDAK ADA RESIZE (UKURAN ASLI) ---
print(f"Gambar dimuat. Ukuran ASLI: {img_full.shape}")
print("MENGGUNAKAN LOGIKA CODE A (LOOP MANUAL) + PSNR.")
print("PERINGATAN: Proses ini akan lambat (bisa menit) karena pixel loop murni.")


gray_full = manual_rgb_to_gray(img_full)


all_images = [img_full, gray_full]
all_titles = ["original_rgb", "original_gray"]
results_data = []


# Setup Simulasi
noise_levels = [0.02, 0.05]
filters = ["mean", "median", "min", "max"]


start_time = time.time()


# --- MULAI SIMULASI ---
for noise_type in ["gaussian", "saltpepper"]:
    for lvl in noise_levels:
       
        print(f"\n--- Processing {noise_type} (lvl {lvl}) ---")
       
        # 1. Generate Noise
        if noise_type == "gaussian":
            noisy_rgb = manual_gaussian_noise(img_full, lvl)
            noisy_gray = manual_gaussian_noise(gray_full, lvl)
        else:
            noisy_rgb = manual_salt_pepper(img_full, lvl)
            noisy_gray = manual_salt_pepper(gray_full, lvl)
           
        all_images.extend([noisy_rgb, noisy_gray])
        all_titles.extend([f"rgb_{noise_type}{lvl}", f"gray{noise_type}_{lvl}"])
       
        # 2. Filter Process
        for f in filters:
            print(f"   > Filter: {f} ... (Mohon tunggu)")
           
            # RGB Process
            res_rgb = manual_filter_process(noisy_rgb, f)
            all_images.append(res_rgb)
            all_titles.append(f"rgb_{noise_type}{lvl}{f}")
           
            mse_v, psnr_v = manual_metrics_calc(img_full, res_rgb)
            results_data.append({"name": f"rgb_{noise_type}{lvl}{f}", "mse": mse_v, "psnr": psnr_v})
           
            # Gray Process
            res_gray = manual_filter_process(noisy_gray, f)
            all_images.append(res_gray)
            all_titles.append(f"gray_{noise_type}{lvl}{f}")
           
            mse_v, psnr_v = manual_metrics_calc(gray_full, res_gray)
            results_data.append({"name": f"gray_{noise_type}{lvl}{f}", "mse": mse_v, "psnr": psnr_v})


end_time = time.time()
print(f"\nSelesai! Waktu total: {end_time - start_time:.2f} detik.")


# Output
print_report(results_data)


# Tampilkan (Batch)
for i in range(0, len(all_images), 8):
    batch_imgs = all_images[i:i+8]
    batch_titles = all_titles[i:i+8]
    if len(batch_imgs) > 0:
        show_batch8(batch_imgs, batch_titles)
