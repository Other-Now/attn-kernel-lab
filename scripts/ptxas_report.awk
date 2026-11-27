# Summarise `nvcc -Xptxas -v` output: registers and spill bytes per kernel. Exits 1 if a flash_* kernel spills.
# usage: awk -f scripts/ptxas_report.awk ptxas.txt
/Compiling entry function/ { split($0, q, "'"); name = q[2] }
/spill stores/ {
    k = split($0, f, " ")
    for (i = 1; i <= k; i++) if (f[i] == "spill" && f[i + 1] == "stores,") spill = f[i - 2]
}
/Used [0-9]+ registers/ {
    match($0, /Used [0-9]+/)
    regs = substr($0, RSTART + 5, RLENGTH - 5)
    printf "%-16s %4s regs %5s B spilled\n", name, regs, spill
    if (name ~ /^flash/ && spill + 0 > 0) bad = 1
}
END { exit bad }
