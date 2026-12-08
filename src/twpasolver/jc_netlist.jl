# Reader of the netlists written by twpasolver.export.write_jc_netlist, for
# JosephsonCircuits.jl >= 0.5 (typed components).
#
#     include(twpasolver_jc_loader_path)   # python: twpasolver.export.JC_LOADER
#     circuit = read_twpasolver_netlist("device.tsv")
#     lin = hblinsolve(ws, circuit)
#
# With `linear = true` every nonlinear inductor becomes an Inductor with its L0.

using JosephsonCircuits

function read_twpasolver_netlist(path::AbstractString; linear::Bool = false)
    netlist = Any[]
    for line in eachline(path)
        (isempty(strip(line)) || startswith(line, "#")) && continue
        name, n1, n2, kind, vals... = split(line, '\t')
        v = parse.(Float64, vals)
        component = if kind == "P"
            Port(round(Int, v[1]); Z0 = v[2])
        elseif kind == "L"
            Inductor(v[1])
        elseif kind == "C"
            Capacitor(iszero(v[2]) ? v[1] : complex(v[1], v[2]))
        elseif kind == "R"
            Resistor(v[1])
        elseif kind == "NL"
            linear ? Inductor(v[1]) : NonlinearInductor(v[1], PolynomialCPR([1.0; v[2:end]]))
        else
            error("unknown component kind $kind in line: $line")
        end
        push!(netlist, (String(name), String(n1), String(n2), component))
    end
    return Circuit(netlist)
end

# Whether any nonlinear inductor has a quadratic term (|c2| > atol): only then does the
# circuit mix three waves, and hbsolve needs `threewavemixing = true`.
threewave(path::AbstractString; atol = 1e-9) = any(eachline(path)) do line
    f = split(line, '\t')
    length(f) >= 6 && f[4] == "NL" && abs(parse(Float64, f[6])) > atol
end
