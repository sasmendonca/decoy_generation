import marimo

__generated_with = "0.19.11"
app = marimo.App()


@app.cell
def _(mo):
    mo.md(r"""
    # Geração de Decoys para Benchmarking de Triagem Virtual

    ## Conceito de Decoy em Quimioinformática

    **Decoys** são compostos utilizados como negativos em benchmarks de triagem virtual (VS). Um bom decoy:

    - **Não é ativo** contra o alvo biológico de interesse (presumidamente inativo)
    - **Imita as propriedades físico-químicas** do composto ativo (MW, logP, HBD, HBA, rotatable bonds, carga)
    - **É topologicamente dissimilar** ao composto ativo (baixa similaridade de Tanimoto)

    Esta estratégia evita o "viés artificial" (*property bias*), onde um modelo de VS distingue ativos de decoys apenas por diferença de propriedades físico-químicas, e não pela complementaridade real com o alvo.

    ## Metodologia: DUD-E Adaptada

    Seguimos a abordagem do **DUD-E (Directory of Useful Decoys – Enhanced)**:

    | Propriedade | Tolerância |
    |---|---|
    | Peso Molecular (MW) | ± 25 Da |
    | logP | ± 1.0 |
    | H-Bond Donors (HBD) | ± 1 |
    | H-Bond Acceptors (HBA) | ± 2 |
    | Rotatable Bonds (RotB) | ± 1 |
    | Carga Formal Líquida | igual |

    Filtragem topológica: **Tanimoto (ECFP4) < 0.35** com relação a todos os ativos.

    ## Compostos Ativos

    - **Fluazuron** – inseticida benzoiluréia, inibidor de síntese de quitina
    - **Fluralaner** – isoxazolina, bloqueador de canais de Cl⁻ dependentes de GABA/glutamato
    - **Umifoxolaner** – isoxazolina de nova geração

    ## Banco de Dados de Decoys

    Consulta ao **ZINC20** (https://zinc20.docking.org) via API REST.
    """)
    return


@app.cell
def _():
    # ── Dependências ──────────────────────────────────────────────────────────────
    # Instale caso necessário:
    #   pip install rdkit requests pandas tqdm

    import os
    import time
    import requests
    import pandas as pd
    from pathlib import Path
    from tqdm.notebook import tqdm

    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem, Draw
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
    from rdkit import DataStructs

    DATA_DIR  = Path(r"C:\Users\sabri\repositorios\tickicide\data")
    OUT_DIR   = DATA_DIR / "decoys"
    OUT_DIR.mkdir(exist_ok=True)

    print("Diretório de saída:", OUT_DIR)
    print("RDKit e dependências carregados com sucesso.")
    return (
        AllChem,
        Chem,
        DATA_DIR,
        DataStructs,
        Descriptors,
        Draw,
        OUT_DIR,
        Path,
        pd,
        rdMolDescriptors,
        requests,
        time,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Carregamento dos Compostos Ativos e Cálculo de Propriedades Físico-Químicas
    """)
    return


@app.cell
def _(
    AllChem,
    Chem,
    DATA_DIR,
    Descriptors,
    Path,
    display,
    pd,
    rdMolDescriptors,
):
    def calc_properties(mol):
        """Calcula propriedades físico-químicas relevantes para seleção de decoys (DUD-E)."""
        mw    = Descriptors.ExactMolWt(mol)
        logp  = Descriptors.MolLogP(mol)
        hbd   = rdMolDescriptors.CalcNumHBD(mol)
        hba   = rdMolDescriptors.CalcNumHBA(mol)
        rotb  = rdMolDescriptors.CalcNumRotatableBonds(mol)
        charge = Chem.rdmolops.GetFormalCharge(mol)
        return {"mw": mw, "logp": logp, "hbd": hbd, "hba": hba, "rotb": rotb, "charge": charge}


    def load_actives(data_dir: Path) -> list[dict]:
        """Lê todos os arquivos SDF do diretório e retorna lista de dicionários com mol + propriedades."""
        actives = []
        for sdf_path in sorted(data_dir.glob("*.sdf")):
            suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True)
            for mol in suppl:
                if mol is None:
                    continue
                name = sdf_path.stem
                mol.SetProp("_Name", name)
                props = calc_properties(mol)
                # ECFP4 fingerprint (raio 2, 2048 bits)
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
                actives.append({"name": name, "mol": mol, "fp": fp, **props})
        return actives


    actives = load_actives(DATA_DIR)

    df_actives = pd.DataFrame([
        {k: v for k, v in a.items() if k not in ("mol", "fp")}
        for a in actives
    ])

    print(f"Compostos ativos carregados: {len(actives)}\n")
    display(df_actives.to_string(index=False))
    return actives, calc_properties


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Consulta ao ZINC20 por Janela de Propriedades (DUD-E)

    Para cada composto ativo, consultamos o ZINC20 REST API com as faixas de propriedades:

    | Parâmetro ZINC API | Significado |
    |---|---|
    | `mw_range` | Peso molecular (Da) |
    | `logp_range` | Coeficiente de partição octanol/água |
    | `hbd_range` | Doadores de ligação de hidrogênio |
    | `hba_range` | Aceptores de ligação de hidrogênio |
    | `rotb_range` | Ligações rotacionáveis |
    | `net_charge_range` | Carga formal líquida |

    A API retorna até **1000 SMILES** por consulta (paginável). Utilizamos o endpoint de substâncias `for-sale` (disponíveis comercialmente).
    """)
    return


@app.cell
def _(actives, requests, time):
    ZINC_BASE = "https://zinc20.docking.org/substances.json"

    # Tolerâncias DUD-E
    TOL = dict(mw=25, logp=1.0, hbd=1, hba=2, rotb=1)

    # Número máximo de candidatos a baixar por ativo antes da filtragem topológica
    MAX_CANDIDATES = 2000
    # Número desejado de decoys por ativo após filtragem
    N_DECOYS_TARGET = 50


    def build_zinc_params(props: dict, page_size: int = 1000, page: int = 1) -> dict:
        """Constrói os parâmetros de consulta REST para o ZINC20."""
        charge = int(props["charge"])
        params = {
            "mw_range":         f"{props['mw'] - TOL['mw']:.1f}-{props['mw'] + TOL['mw']:.1f}",
            "logp_range":       f"{props['logp'] - TOL['logp']:.1f}-{props['logp'] + TOL['logp']:.1f}",
            "hbd_range":        f"{max(0, props['hbd'] - TOL['hbd'])}-{props['hbd'] + TOL['hbd']}",
            "hba_range":        f"{max(0, props['hba'] - TOL['hba'])}-{props['hba'] + TOL['hba']}",
            "rotb_range":       f"{max(0, props['rotb'] - TOL['rotb'])}-{props['rotb'] + TOL['rotb']}",
            "net_charge_range": f"{charge}-{charge}",
            "count":            page_size,
            "page":             page,
        }
        return params


    def query_zinc(props: dict, max_candidates: int = MAX_CANDIDATES) -> list[str]:
        """
        Consulta o ZINC20 e retorna lista de SMILES candidatos.
        Pagina automaticamente até atingir max_candidates ou esgotar resultados.
        """
        smiles_list = []
        page = 1
        page_size = min(1000, max_candidates)

        while len(smiles_list) < max_candidates:
            params = build_zinc_params(props, page_size=page_size, page=page)
            try:
                resp = requests.get(ZINC_BASE, params=params, timeout=30)
                resp.raise_for_status()
                data = resp.json()
            except requests.exceptions.RequestException as e:
                print(f"  [AVISO] Erro na consulta ZINC (página {page}): {e}")
                break

            if not data:
                break

            batch = [entry["smiles"] for entry in data if "smiles" in entry]
            smiles_list.extend(batch)

            if len(batch) < page_size:
                break  # sem mais páginas

            page += 1
            time.sleep(0.5)  # respeitar rate-limit

        return smiles_list[:max_candidates]


    # ── Executar consulta para cada ativo ─────────────────────────────────────────
    print("Consultando ZINC20...\n")
    candidates_by_active: dict[str, list[str]] = {}

    for _active in actives:
        _props = {k: _active[k] for k in ("mw", "logp", "hbd", "hba", "rotb", "charge")}
        print(f"► {_active['name']}")
        print(f"  MW={_props['mw']:.1f}  logP={_props['logp']:.2f}  "
              f"HBD={_props['hbd']}  HBA={_props['hba']}  RotB={_props['rotb']}  Charge={_props['charge']}")

        _smiles = query_zinc(_props, max_candidates=MAX_CANDIDATES)
        candidates_by_active[_active["name"]] = _smiles
        print(f"  Candidatos obtidos: {len(_smiles)}\n")

    print("Consulta concluída.")
    return N_DECOYS_TARGET, candidates_by_active


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Filtragem por Dissimilaridade Topológica (Tanimoto ECFP4 < 0.35)

    Dos candidatos obtidos pelo ZINC, descartamos qualquer composto que apresente similaridade de Tanimoto ≥ 0.35 com **qualquer** um dos compostos ativos do conjunto. Isso garante que os decoys não sejam coincidentemente similares a nenhum ativo já conhecido.
    """)
    return


@app.cell
def _(
    AllChem,
    Chem,
    DataStructs,
    N_DECOYS_TARGET,
    actives,
    calc_properties,
    candidates_by_active: dict[str, list[str]],
):
    TANIMOTO_CUTOFF = 0.35   # limiar máximo de similaridade ECFP4 com qualquer ativo

    # Fingerprints de todos os ativos (para filtragem cruzada)
    all_active_fps = [a["fp"] for a in actives]


    def smiles_to_fp(smi: str):
        """Converte SMILES em fingerprint ECFP4 (2048 bits). Retorna None se inválido."""
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None, None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
        return mol, fp


    def filter_decoys(smiles_list: list[str],
                      active_fps: list,
                      cutoff: float = TANIMOTO_CUTOFF,
                      target_n: int = N_DECOYS_TARGET) -> list[dict]:
        """
        Filtra candidatos ZINC:
          - Remove SMILES inválidos
          - Remove compostos com Tanimoto >= cutoff com qualquer ativo
          - Retorna até target_n decoys com seus metadados
        """
        selected = []
        seen_fps = []  # para eliminar duplicatas entre decoys

        for smi in smiles_list:
            if len(selected) >= target_n:
                break

            mol, fp = smiles_to_fp(smi)
            if fp is None:
                continue

            # Verificar similaridade com todos os ativos
            sims_to_actives = DataStructs.BulkTanimotoSimilarity(fp, active_fps)
            if max(sims_to_actives) >= cutoff:
                continue  # muito similar a um ativo → descartar

            # Verificar duplicata entre os próprios decoys selecionados
            if seen_fps:
                sims_internal = DataStructs.BulkTanimotoSimilarity(fp, seen_fps)
                if max(sims_internal) >= 0.9:
                    continue  # muito similar a outro decoy já selecionado

            props = calc_properties(mol)
            selected.append({"smiles": smi, "mol": mol, **props})
            seen_fps.append(fp)

        return selected


    # ── Filtrar para cada ativo ────────────────────────────────────────────────────
    print("Filtrando candidatos por dissimilaridade topológica...\n")
    decoys_by_active: dict[str, list[dict]] = {}

    for _active in actives:
        _name = _active["name"]
        _candidates = candidates_by_active.get(_name, [])
        print(f"► {_name}: {len(_candidates)} candidatos → filtrando...", end=" ")

        _decoys = filter_decoys(
            smiles_list=_candidates,
            active_fps=all_active_fps,
            cutoff=TANIMOTO_CUTOFF,
            target_n=N_DECOYS_TARGET,
        )
        decoys_by_active[_name] = _decoys
        print(f"{len(_decoys)} decoys selecionados")

    print("\nFiltragem concluída.")
    return (decoys_by_active,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Resumo e Visualização dos Decoys Selecionados
    """)
    return


@app.cell
def _(
    AllChem,
    DataStructs,
    Draw,
    actives,
    decoys_by_active: dict[str, list[dict]],
    pd,
):
    from IPython.display import display as ipy_display, HTML
    import math


    def show_decoy_summary(actives, decoys_by_active):
        """Mostra tabela comparativa de propriedades: ativo vs. média dos decoys."""
        rows = []
        for act in actives:
            act_name = act["name"]
            act_decoys = decoys_by_active.get(act_name, [])
            if not act_decoys:
                continue
            df_d = pd.DataFrame([{k: v for k, v in d.items() if k not in ("mol",)} for d in act_decoys])
            rows.append({
                "Composto":          act_name,
                "MW_ativo":          f"{act['mw']:.1f}",
                "MW_decoy_média":    f"{df_d['mw'].mean():.1f} ± {df_d['mw'].std():.1f}",
                "logP_ativo":        f"{act['logp']:.2f}",
                "logP_decoy_média":  f"{df_d['logp'].mean():.2f} ± {df_d['logp'].std():.2f}",
                "HBD_ativo":         act['hbd'],
                "HBA_ativo":         act['hba'],
                "RotB_ativo":        act['rotb'],
                "N_decoys":          len(act_decoys),
            })
        df_summary = pd.DataFrame(rows)
        ipy_display(df_summary)


    show_decoy_summary(actives, decoys_by_active)

    # ── Visualizar os primeiros 8 decoys de cada ativo ────────────────────────────
    from IPython.display import Image as IPyImage

    for _active in actives:
        _name = _active["name"]
        _decoys = decoys_by_active.get(_name, [])
        if not _decoys:
            print(f"{_name}: nenhum decoy encontrado.")
            continue

        _mols_to_draw = [d["mol"] for d in _decoys[:8]]
        _labels = [
            f"T={DataStructs.TanimotoSimilarity(_active['fp'], AllChem.GetMorganFingerprintAsBitVect(d['mol'], radius=2, nBits=2048)):.3f}"
            for d in _decoys[:8]
        ]

        _img = Draw.MolsToGridImage(
            _mols_to_draw,
            molsPerRow=4,
            subImgSize=(300, 200),
            legends=_labels,
        )
        print(f"\n─── Decoys de {_name} (Tanimoto vs. ativo) ───")
        ipy_display(_img)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Exportação dos Decoys

    Os decoys são salvos em dois formatos:

    - **SDF** (`data/decoys/<composto>_decoys.sdf`) — para uso direto em docking (AutoDock, Glide, GNINA, etc.)
    - **CSV** (`data/decoys/<composto>_decoys.csv`) — propriedades tabeladas para análise estatística
    """)
    return


@app.cell
def _(Chem, OUT_DIR, Path, decoys_by_active: dict[str, list[dict]], pd):
    def export_decoys(decoys_by_active: dict, out_dir: Path):
        """
        Salva os decoys de cada composto ativo em SDF e CSV.
        Cada molécula no SDF recebe propriedades físico-químicas como campos de dado.
        """
        for active_name, decoys in decoys_by_active.items():
            if not decoys:
                print(f"[AVISO] {active_name}: sem decoys para exportar.")
                continue

            # ── SDF ──────────────────────────────────────────────────────────────
            sdf_path = out_dir / f"{active_name}_decoys.sdf"
            writer = Chem.SDWriter(str(sdf_path))
            for i, d in enumerate(decoys, start=1):
                mol = d["mol"]
                mol.SetProp("_Name",  f"{active_name}_decoy_{i:03d}")
                mol.SetProp("SMILES", d["smiles"])
                mol.SetProp("MW",     f"{d['mw']:.3f}")
                mol.SetProp("logP",   f"{d['logp']:.3f}")
                mol.SetProp("HBD",    str(d["hbd"]))
                mol.SetProp("HBA",    str(d["hba"]))
                mol.SetProp("RotB",   str(d["rotb"]))
                mol.SetProp("Charge", str(d["charge"]))
                mol.SetProp("Source", "ZINC20")
                writer.write(mol)
            writer.close()

            # ── CSV ──────────────────────────────────────────────────────────────
            csv_path = out_dir / f"{active_name}_decoys.csv"
            df = pd.DataFrame([
                {
                    "name":   f"{active_name}_decoy_{i:03d}",
                    "smiles": d["smiles"],
                    "mw":     round(d["mw"], 3),
                    "logp":   round(d["logp"], 3),
                    "hbd":    d["hbd"],
                    "hba":    d["hba"],
                    "rotb":   d["rotb"],
                    "charge": d["charge"],
                    "source": "ZINC20",
                }
                for i, d in enumerate(decoys, start=1)
            ])
            df.to_csv(csv_path, index=False)

            print(f"✓ {active_name}: {len(decoys)} decoys exportados → {sdf_path.name} | {csv_path.name}")


    export_decoys(decoys_by_active, OUT_DIR)
    print(f"\nTodos os arquivos salvos em: {OUT_DIR}")
    return


if __name__ == "__main__":
    app.run()
