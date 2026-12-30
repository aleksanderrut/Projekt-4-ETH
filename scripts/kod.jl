using Random
using DelimitedFiles
using LinearAlgebra
using Random
using Statistics
using SparseArrays

# Losowanie rozkąłd jednostajny
function losuj_punkty(N::Int, a::Real, b::Real)
    punkty = a .+ (b - a) .* rand(N)
    return punkty
end

# Obliczanie odstępów energetycznych
function gen_s(E)
    s = zeros(Float64, length(E) - 1)
    for i in 1:length(s)
        s[i] = E[i+1] - E[i]
    end
    return s
end

# Obliczanie gap ratio
function gen_r(s)
    r = zeros(Float64, length(s) - 1)
    for i in 1:length(r)
        r[i] = min(s[i], s[i+1]) / max(s[i], s[i+1])
    end
    return r
end

# Generowanie znormalizowanego histogramu
function gen_histogram(dane, bin::Real)
    N_bin = max(1, ceil(Int, maximum(dane) / bin)) # Liczba przedziałów histogramu
    s_values = (collect(1:N_bin) .- 0.5) .* bin # Środki przedziałów

    histogram = zeros(Float64, N_bin)
    for x in dane
        i = min(floor(Int, x / bin) + 1, N_bin)
        histogram[i] += 1
    end
    histogram ./= length(dane) * bin # noramalizacja
    return hcat(s_values, histogram)
end

# Wybór środkowych 85% widma energetycznego
function wybierz_widmo(E, fraction::Real)
    L = length(E)
    if L == 2
        return E
    end
    N_srodek = max(3, floor(Int, fraction * L))
    i_min = (L - N_srodek) ÷ 2 + 1
    i_max = i_min + N_srodek - 1
    return E[i_min:i_max]
end

# Liczenie PR dla środkowych 80% widma
function gen_PR(eigenvectors, fraction::Real)
    L = size(eigenvectors, 2)

    indeksy = wybierz_widmo(1:L, fraction) # Wybór środkowej części widma 80% tak wczesniej 
    eigenvectors_srodek = eigenvectors[:, indeksy]

    IPR = vec(sum(abs2.(eigenvectors_srodek).^2, dims=1)) # Liczenie IPR
    PR = 1.0 ./ IPR # LLiczenie PR
    return PR
end

# Generowanie bazy XXZ
function gen_baza_xxz(L::Int; mag=:all)
    # Rozmiar bazy w zależności od trybu
    rozmiar_pelnej_bazy = 1 << L # przesówanie bitowe jedynki w lewo o L mijesc
    if mag == :all
        liczba_stanow = rozmiar_pelnej_bazy
        sektory = 0:L #sektor zdefiniowany przez liczbę N_up w nim
    elseif mag isa Real
        N_up = L/2 + mag # N_up = (N_up+N_down)/2 + (N_up - N_down)/2 
        N_up = Int(N_up) # tka dla pewność
        liczba_stanow = binomial(L, N_up)
        sektory = N_up:N_up #sektor zdefiniowany prz liczbę N_up w nim np.3:3 -> 3
    end
    # Tworzenie baz z uwzgledeniem sektorów magnetyzacji
    baza_int = zeros(Int, liczba_stanow)
    i = 1 # bo Julia
    for N_up_sektor in sektory
        for state in 0:(rozmiar_pelnej_bazy - 1)
            if count_ones(state) == N_up_sektor
                baza_int[i] = state
                i = i + 1
            end
        end
    end
    # Odwzorowanie odworotne stan -> indeks w bazie, zapisanw jako słownik
    indeks_odwrotny = Dict{Int, Int}() # typ słownik w juli
    for (i, state) in enumerate(baza_int)
        indeks_odwrotny[state] = i
    end
    println("LICZBA STANOW: ")
    println(liczba_stanow)
    # Zamiana bazy na zapis binarny
    baza_bit = [string(state, base=2, pad=L) for state in baza_int]
    return baza_int, baza_bit, indeks_odwrotny
end

# Generowanie ham XXZ
function gen_ham_xxz(L::Int, J::Real, Delta::Real, J2::Real, g::Real, PBC::Bool, baza_int::Vector{Int}, indeks_odwrotny::Dict{Int, Int}; hbd::Real=0.0)
    #tworzenie macierzy Hamiltonianu
    ile_stanow = length(baza_int)
    H = spzeros(ComplexF64, ile_stanow, ile_stanow)
        
    # Liczba połączeń między sąsiednimi spinami
    liczba_polaczen = L - 1
    if PBC == true && L > 2
        liczba_polaczen += 1
    end

    #pętla po stanch
    for i in 1:length(baza_int)
        state = baza_int[i]
        #pętla po możliwych przeskokach; najbliżzsi sąsiedzi
        for bit_s in 0:(liczba_polaczen - 1)
            #struktura poąłczeń (dla PBC ostatni łączy się z pierwszym)
            if bit_s == L - 1 
                bit_t = 0
            else
                bit_t = bit_s + 1
            end
            #odczyt spinów z uzyciem bitowego and (bit&1) 0 = down, 1 = up
            spin_s = (state >> bit_s) & 1
            spin_t = (state >> bit_t) & 1

            # CZĘŚĆ DIAGONALNA
            if spin_s == spin_t
                H[i, i] += (J*Delta)/4
            else
                H[i, i] -= (J*Delta)/4
            end
            # CZĘŚĆ POZADIAGONALNA
            if spin_s != spin_t
                # Zamiana dwóch spinów przez XOR - ⊻ a to | - to or
                new_state = state ⊻ ((1 << bit_s) | (1 << bit_t))
                new_index = indeks_odwrotny[new_state] # Indeks nowego stanu w bazie
                H[new_index, i] += J / 2
            end
        end
        #pętla po możliwych przeskokach; kolejni sąsiadów
        liczba_polaczen_2 = L - 2
        if PBC == true && L > 2
            liczba_polaczen_2 = L
        end
        for bit_s in 0:(liczba_polaczen_2 - 1)
            bit_t = (bit_s + 2) % L
            spin_s = (state >> bit_s) & 1
            spin_t = (state >> bit_t) & 1
            # CZĘŚĆ DIAGONALNA
            if spin_s == spin_t
                H[i, i] += (J2 * Delta) / 4
            else
                H[i, i] -= (J2 * Delta) / 4
            end
            # CZĘŚĆ POZADIAGONALNA
            if spin_s != spin_t
                new_state = state ⊻ ((1 << bit_s) | (1 << bit_t))
                new_index = indeks_odwrotny[new_state]
                H[new_index, i] += J2 / 2
            end
        end
        #lokalne pole magnetyczne na pierwszym węźle
        spin_1 = state & 1
        H[i, i] += hbd * (spin_1 - 0.5)
        #lokalne pole magnetyczne na węźle L/2
        bit_srodek = div(L, 2) - 1
        spin_srodek = (state >> bit_srodek) & 1
        H[i, i] += g * (spin_srodek - 0.5)
    end
    # pomieniecie zerowych elemntów w zapiscie
    dropzeros!(H)
    return H
end

# Generowanie operatorów prądu spinowego i prądu energii
function gen_operatory_pradu(L::Int, J::Real, Delta::Real, PBC::Bool, baza_int::Vector{Int}, indeks_odwrotny::Dict{Int, Int})
    ile_stanow = length(baza_int)
    JS = spzeros(ComplexF64, ile_stanow, ile_stanow)
    JE = spzeros(ComplexF64, ile_stanow, ile_stanow)
    # Liczba połączeń dla prądu spinowego
    liczba_polaczen = L - 1
    if PBC == true && L > 2
        liczba_polaczen += 1
    end
    # Zakres środkowego węzła dla prądu energii
    srodek_min = 1
    srodek_max = L - 2
    #Wwarunek dla PBC
    if PBC == true && L > 2
        srodek_min = 0
        srodek_max = L - 1
    end
    # Pętla po stanach bazowych
    for i in 1:ile_stanow
        state = baza_int[i]

        # JS ############################################################
        for bit_s in 0:(liczba_polaczen - 1)
            bit_t = (bit_s + 1) % L
            spin_s = (state >> bit_s) & 1
            spin_t = (state >> bit_t) & 1
            #hopping miedzy wezłami 
            if spin_s != spin_t
                new_state = state ⊻ ((1 << bit_s) | (1 << bit_t))
                new_index = indeks_odwrotny[new_state]
                JS[new_index, i] += 1im * J / 2 * (spin_t - spin_s)
            end
        end

        # JE ############################################################
        for bit_j in srodek_min:srodek_max
            # Trzy sąsiednie węzły
            bit_l = mod(bit_j - 1, L)
            bit_r = mod(bit_j + 1, L)
            spin_l = (state >> bit_l) & 1
            spin_j = (state >> bit_j) & 1
            spin_r = (state >> bit_r) & 1
            # Wartości własne operatorów Sz
            Sz_l = spin_l - 0.5
            Sz_j = spin_j - 0.5
            Sz_r = spin_r - 0.5
            # S_l^- Sz_j S_r^+ - S_l^+ Sz_j S_r^-
            if spin_l != spin_r
                new_state = state ⊻ ((1 << bit_l) | (1 << bit_r))
                new_index = indeks_odwrotny[new_state]
                JE[new_index, i] += 1im * J^2 / 2 * Sz_j * (spin_l - spin_r)
            end
            # Delta * (S_l^+ S_j^- Sz_r - S_l^- S_j^+ Sz_r)
            if spin_l != spin_j
                new_state = state ⊻ ((1 << bit_l) | (1 << bit_j))
                new_index = indeks_odwrotny[new_state]
                JE[new_index, i] += 1im * J^2 * Delta / 2 * Sz_r * (spin_j - spin_l)
            end
            # Delta * (Sz_l S_j^+ S_r^- - Sz_l S_j^- S_r^+)
            if spin_j != spin_r
                new_state = state ⊻ ((1 << bit_j) | (1 << bit_r))
                new_index = indeks_odwrotny[new_state]
                JE[new_index, i] += 1im * J^2 * Delta / 2 * Sz_l * (spin_r - spin_j)
            end
        end
    end
    # pomieniecie zerowych elemntów w zapiscie
    dropzeros!(JS)
    dropzeros!(JE)
    return JS, JE
end

# Obliczanie norm komutatorów Hamiltonianu z operatorami prądu
function gen_normy_komutatorow(H, JS, JE, parametry)
    H_sparse = sparse(H)
    # Komutator z JS
    komutator_JS = H_sparse * JS - JS * H_sparse
    norma_JS = norm(komutator_JS)
    # Komutator z JE
    komutator_JE = H_sparse * JE - JE * H_sparse
    norma_JE = norm(komutator_JE)
    wyniki = [norma_JS norma_JE]
    save_data(wyniki, "normy_komutatorow_$(parametry)")
    return norma_JS, norma_JE
end

# Generowanie operatorów A1 i A2
function gen_operatory_A1_A2(L::Int, PBC::Bool, baza_int::Vector{Int},
                            indeks_odwrotny::Dict{Int, Int})

    D = length(baza_int)

    A1 = spzeros(Float64, D, D)
    A2 = spzeros(Float64, D, D)

    liczba_polaczen = L - 1
    if PBC && L > 2
        liczba_polaczen += 1
    end

    for i in 1:D
        state = baza_int[i]

        for bit_s in 0:(liczba_polaczen - 1)

            bit_t = (bit_s + 1) % L

            spin_s = (state >> bit_s) & 1
            spin_t = (state >> bit_t) & 1

            # A1 - człon oddziaływania
            A1[i, i] += (spin_s - 0.5) * (spin_t - 0.5)

            # A2 - człon kinetyczny
            if spin_s != spin_t
                new_state = state ⊻ ((1 << bit_s) | (1 << bit_t))
                new_index = indeks_odwrotny[new_state]

                A2[new_index, i] += 1.0
            end
        end
    end

    dropzeros!(A1)
    dropzeros!(A2)

    return A1, A2
end


# Uśrednianie wartości y w przedziałach zmiennej x
function gen_srednie_okien(x, y, bin::Real)

    if isempty(x)
        return zeros(Float64, 0, 3)
    end

    # Wyznaczenie przedziałów
    indeksy = floor.(Int, x ./ bin .+ 0.5)

    k_min = minimum(indeksy)
    k_max = maximum(indeksy)

    liczba_okien = k_max - k_min + 1

    suma = zeros(Float64, liczba_okien)
    licznik = zeros(Int, liczba_okien)

    # Sumowanie elementów należących do poszczególnych przedziałów
    for i in eachindex(x)

        k = indeksy[i] - k_min + 1

        suma[k] += y[i]
        licznik[k] += 1

    end

    # Środki przedziałów
    srodki = (k_min:k_max) .* bin

    # Wybór niepustych przedziałów
    niepuste = licznik .> 0

    srednie = suma[niepuste] ./ licznik[niepuste]

    return hcat(srodki[niepuste], srednie, licznik[niepuste])
end


# Obliczanie średniej |A_nm|^2, Gamma oraz K
function gen_statystyki_pozadiagonalne(omega, A_nm, bin::Real; tol=1e-12)

    if isempty(omega)
        return zeros(Float64, 0, 3), zeros(Float64, 0, 4)
    end

    # Wyznaczenie przedziałów omega
    indeksy = floor.(Int, omega ./ bin .+ 0.5)

    k_min = minimum(indeksy)
    k_max = maximum(indeksy)

    liczba_okien = k_max - k_min + 1

    suma_1 = zeros(Float64, liczba_okien)
    suma_2 = zeros(Float64, liczba_okien)
    suma_4 = zeros(Float64, liczba_okien)

    licznik = zeros(Int, liczba_okien)

    for i in eachindex(omega)

        k = indeksy[i] - k_min + 1

        a = abs(A_nm[i])

        suma_1[k] += a
        suma_2[k] += a^2
        suma_4[k] += a^4

        licznik[k] += 1

    end

    # Pominięcie pustych przedziałów
    niepuste = licznik .> 0

    srodki = ((k_min:k_max) .* bin)[niepuste]

    licznik = licznik[niepuste]

    # Obliczanie momentów
    M1 = suma_1[niepuste] ./ licznik
    M2 = suma_2[niepuste] ./ licznik
    M4 = suma_4[niepuste] ./ licznik

    Gamma = fill(NaN, length(srodki))
    K = fill(NaN, length(srodki))

    # Obliczanie Gamma i kurtozy
    for i in eachindex(srodki)

        if M1[i] > 0 && M2[i] > tol^2

            Gamma[i] = M2[i] / M1[i]^2
            K[i] = M4[i] / M2[i]^2

        end
    end

    srednie = hcat(srodki, M2, licznik)
    statystyki = hcat(srodki, Gamma, K, licznik)

    return srednie, statystyki
end


# Generowanie znormalizowanego histogramu
function gen_histogram_ETH(dane, liczba_binow::Int)

    if isempty(dane)
        return zeros(Float64, 0, 2)
    end

    # Symetryczny zakres histogramu
    granica = max(maximum(abs, dane), 1e-12)

    bin = 2 * granica / liczba_binow

    srodki = -granica .+ ((1:liczba_binow) .- 0.5) .* bin

    histogram = zeros(Float64, liczba_binow)

    for x in dane

        i = floor(Int, (x + granica) / bin) + 1
        i = clamp(i, 1, liczba_binow)

        histogram[i] += 1

    end

    histogram ./= length(dane) * bin

    return hcat(srodki, histogram)
end

# Zapis do pliku .data
function save_data(data, filename)
    folder = joinpath(@__DIR__, "..", "data")
    mkpath(folder)

    filename *= ".data"
    filepath = joinpath(folder, filename)
    writedlm(filepath, data)

    println("Zapisano do pliku:")
    println(filepath)
end

####################################################################################################################
function main()
    # PARAMETRY UKŁADU
    L = 14
    J = 1.0
    Delta = 0.75
    J2 = 0.0
    g = 0.0
    hbd = 0.0
    PBC = true
    N_up = 7
    #mag = N_up - L / 2
    mag = 0 # odpowiednik m=7 dla L=14 

    # parametry = "L$(L)_J$(J)_Delta$(Delta)_J2$(J2)_g$(g)_hbd$(hbd)_mag$(mag)_PBC$(PBC)" # Parametry do nazwy plików

    baza_int, baza_bit, indeks_odwrotny = gen_baza_xxz(L; mag=mag)
    H = gen_ham_xxz(L, J, Delta, J2, g, PBC, baza_int, indeks_odwrotny; hbd=hbd)

    JS, JE = gen_operatory_pradu(L, J, Delta, PBC, baza_int, indeks_odwrotny)

    # zad 1
    # println("Diagonalizacja JS")
    # wartosci_JS = eigvals(Hermitian(Matrix(JS)))
    # save_data(wartosci_JS, "widmo_JS_$(parametry)")

    # println("Diagonalizacja JE")
    # wartosci_JE = eigvals(Hermitian(Matrix(JE)))
    # save_data(wartosci_JE, "widmo_JE_$(parametry)")

    # # Obliczanie i zapisywanie norm komutatorów
    # norma_JS, norma_JE = gen_normy_komutatorow(H, JS, JE, parametry)

    # zad 2 
    bin_E = 0.02
    bin_omega = 0.05

    E_min = -0.1
    E_max = 0.1

    omega_min = -0.1
    omega_max = 0.1

    liczba_binow = 61
    tol = 1e-12

    parametry = "L$(L)_J$(J)_Delta$(Delta)_J2$(J2)_g$(g)_hbd$(hbd)_mag$(mag)_PBC$(PBC)"
    # Generowanie pozostałych obserwabli
    A1, A2 = gen_operatory_A1_A2(L, PBC, baza_int, indeks_odwrotny)
    operatory = [("A1", A1), ("A2", A2), ("A3", JS), ("A4", JE)]

    println("Diagonalizacja Hamiltonianu")
    energie, wektory_wlasne = eigen(Symmetric(Matrix(real.(H))))

    # Wybór par stanów do punktów 2, 3 i 4 tego zadania
    D = size(H, 1)# rozmiar przestrzeni Hilberta
    pary = Tuple{Int, Int}[]
    omega = Float64[]
    for n in 1:D
        for m in 1:D
            if n == m # skip elementó diagonalnych
                continue
            end
            E_srednie = (energie[n] + energie[m]) / 2 # czy ich róznica mieśc się w przedziale
            if E_min <= E_srednie <= E_max
                push!(pary, (n, m))
                push!(omega, energie[n] - energie[m])
            end
        end
    end

    # Pętla po wszystkich czterech obserwablach
    for (nazwa, A) in operatory
        println("Teraz: ", nazwa)

        # Odejmowanawnie średniej od operatoraa i normalizacja
        srednia = real(tr(A)) / D
        A = A - spdiagm(0 => fill(srednia, D))
        norma = sqrt(sum(abs2, A) / D)
        A = A / norma

        A_E = wektory_wlasne' * (A * wektory_wlasne) # Obserwabla zapisana w bazie eenergi włąsnych hamltoaniu

        #Podpunkty 2, 3 i 4 
        A_nm = [A_E[n, m] for (n, m) in pary] # zapisanie tych elementów z posczegolnych par

        # Liczenie Gamma i K - punkt 3 
        srednie_offdiag, statystyki = gen_statystyki_pozadiagonalne(omega, A_nm, bin_omega; tol=tol)


        # PUNKT 1 ###################################################
        gestosc_energii = energie ./ L
        A_nn = real.(diag(A_E))
        #Srednie i Binaryzacja po omega
        srednie_diag = gen_srednie_okien(gestosc_energii, A_nn, bin_E)
        save_data(hcat(gestosc_energii, A_nn), "diag_$(nazwa)_$(parametry)")
        save_data(srednie_diag,"diag_srednia_$(nazwa)_$(parametry)_bin$(bin_E)")

        # PUNKT 2 ###################################################
        save_data(hcat(omega, abs2.(A_nm)), "offdiag_$(nazwa)_$(parametry)_Emin$(E_min)_Emax$(E_max)")
        save_data(srednie_offdiag, "offdiag_srednia_$(nazwa)_$(parametry)_Emin$(E_min)_Emax$(E_max)_bin$(bin_omega)")

        # PUNKT 3 ###################################################
        save_data(statystyki, "Gamma_K_$(nazwa)_$(parametry)_Emin$(E_min)_Emax$(E_max)_bin$(bin_omega)")

        # PUNKT 4 ###################################################
        indeksy = (omega .>= omega_min) .& (omega .<= omega_max) # Dodatkowe ograniczenie omega
        A_nm_hist = A_nm[indeksy] # wyciecie wieksze o nowy warunek
        if nazwa == "A3" || nazwa == "A4" # Wybór rzeczywista lub urojona
            dane = imag.(A_nm_hist)
        else
            dane = real.(A_nm_hist)
        end
        # Histogram
        histogram = gen_histogram_ETH(dane, liczba_binow)
        #Prametry do gussa
        mu = mean(dane)
        wariancja = var(dane; corrected=false)

        save_data(histogram, "hist_$(nazwa)_$(parametry)_Emin$(E_min)_Emax$(E_max)_wmin$(omega_min)_wmax$(omega_max)_bins$(liczba_binow)")
        save_data([mu wariancja length(dane)], "hist_statystyki_$(nazwa)_$(parametry)_Emin$(E_min)_Emax$(E_max)_wmin$(omega_min)_wmax$(omega_max)_bins$(liczba_binow)")
    end
end

main()