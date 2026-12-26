# Patch artifacts

## v3: `gpu-unlock-3.0.0-beta.bar64.patch` (current, stock NVIDIA driver)

Tracked-source diff against [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock)
branch `3.0.0-beta` commit `9c121fc` (latest upstream `3.0.0-beta` commit as of
2026-12-26).

Because `gpu-unlock 3.0.0-beta` unlocks native PCIe P2P via the SYS PRI Trap #30
mailbox, **no patches to `nvidia-open` are required** — verified on stock
unmodified `nvidia-595.99.02` and `nvidia-595.112.07` (Linux `7.0.0-48` and
`7.0.0-56`), alongside DOCA-OFED `nvidia-peermem`.

The 9-file patch adds 5 focused adaptations for modified 48 GB RTX 4090 (`10de:2684`) cards:

1. **AD102 64 GiB BAR1 advertisement (`bar1_64g=1`)**: appends the validated
   Level-3 ReBAR writes (`0x88ff4`, `0x88724`, `0x88dcc`) in `recipes.c` for
   external resize/layout by `gbr_layout`.
2. **48 GB top-12 MiB carveout tolerance (`memory.c`, `vpr.c`)**: resolves
   `-ERANGE (-34)` when `LOCAL_MEMORY_RANGE` decodes `49,152 MiB` while the
   modified VBIOS reports `49,140 MiB` in `GFW_FB_SIZE` (preserving strict
   accounting for both non-ECC and inline-ECC modes).
3. **Native devinit inline ECC detection (`unlock.c`, `memory.c`)**: detects
   when board devinit has already activated GDDR6X inline ECC (`range` bit 30 +
   `ecc_readout`) and preserves native hardware ECC without redundant scrub.
4. **Non-ECC VBIOS override tolerance (`unlock.c`)**: downgrades optional VBIOS
   override capture failure to a warning when ECC is disabled on modded VBIOS.
5. **BAR0 `vram.c` late-map guard**: defers `pci_iomap_range` until `nvidia`
   binds, preventing races with early `pre-udev` BAR1 relocation.

## v2 (superseded): `p2p48g-595.99.02-port.patch`

Historical tracked-source diff used in v2 to build patched `nvidia-open 595.99.02`
kernel modules with dynamic BAR1 P2P before `gpu-unlock 3.0.0-beta` native P2P
eliminated the need to patch NVIDIA's driver.

Neither patch contains NVIDIA firmware, model weights, credentials, or compiled
kernel modules.
