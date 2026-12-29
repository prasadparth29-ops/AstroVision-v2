Test set: 500 crops (256x256), synthetic Poisson + Gaussian noise, fixed seed.

| Noise level | Method | PSNR (dB) | SSIM |
|---|---|---|---|
| light (scale 120, sigma 0.005) | no denoising | 28.52 | 0.4773 |
| light (scale 120, sigma 0.005) | non-local means (h=8) | 39.55 | 0.9551 |
| light (scale 120, sigma 0.005) | U-Net (yours) | 42.16 | 0.9744 |
| medium (scale 60, sigma 0.015) | no denoising | 25.14 | 0.3317 |
| medium (scale 60, sigma 0.015) | non-local means (h=12) | 37.05 | 0.9323 |
| medium (scale 60, sigma 0.015) | U-Net (yours) | 41.13 | 0.9678 |
| heavy (scale 30, sigma 0.03) | no denoising | 21.82 | 0.2067 |
| heavy (scale 30, sigma 0.03) | non-local means (h=16) | 34.27 | 0.8776 |
| heavy (scale 30, sigma 0.03) | U-Net (yours) | 39.16 | 0.9480 |
