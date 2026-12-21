<div align="center">

# PlaneSynth
### Simulador de Voo 6-DOF, Suíte Sintética de Sensores e Visualizador 3D de Predições

[Read in English](README.md)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Starlette](https://img.shields.io/badge/Starlette-WebSockets-2F855A)](https://www.starlette.io/)
[![Plotly](https://img.shields.io/badge/Plotly-3D%20Viz-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)
[![Workflow](https://img.shields.io/badge/Workflow-Antigravity-purple)]()

[![Domain](https://img.shields.io/badge/Domain-Flight%20Dynamics%20%26%20Sensor%20Simulation-orange)]()

Este repositório reúne um simulador físico de voo com 6 graus de liberdade (6-DOF), um gerador sintético de sensores IMU/GPS e um visualizador web 3D unificado para simulação ao vivo, reprodução de sessões e validação de predições de trajetória com limites de covariância. Foi projetado como ambiente de testes para desenvolver, depurar e validar visualmente estimadores de estado e filtros de Kalman em relação à verdade de referência (*ground truth*).

</div>

---

<div align="center">

## Galeria Visual

<!-- FIGURE 1 BLOCK -->
<p></p>
<div align="center" style="margin-bottom: 50px;">
  <p style="margin: 0 0 5px 0; line-height: 1.2;">
    Figura 1: Interface em tempo real do simulador de voo 6-DOF com controles, instrumentos e telemetria ao vivo.<br>
  </p>
  <img src=".docs/planesynth_scrsht.png" alt="Interface do Simulador de Voo 6-DOF PlaneSynth" width="85%" style="margin-top: 5px;">
</div>

<!-- FIGURE 2 BLOCK -->
<p></p>
<div align="center" style="margin-bottom: 30px;">
  <p style="margin: 0 0 5px 0; line-height: 1.2;">
    Figura 2: Modo de visualização de predição com tubo de covariância 3D, vetor de erro e métricas de consistência em tempo real.<br>
  </p>
  <img src=".docs/planesynth_scrsht_val.png" alt="Visualizador de Predição de Trajetória PlaneSynth" width="85%" style="margin-top: 5px;">
</div>

</div>

---

## Arquitetura do Projeto

O código é organizado em um núcleo modular de simulação e sensores (`planesynth/`) integrado a uma interface web em tempo real e a um ponto de entrada CLI (`main.py`).

### Núcleo de Simulação e Trajetórias (`planesynth/`)
- **Dinâmica de Voo 6-DOF (`physics.py`):** `FlightSimulator` e `simulate_trajectory` integram a dinâmica de corpo rígido da aeronave com propagação de atitude por quatérnions, curva de sustentação por partes (`compute_wing_cl`), empuxo polinomial (`compute_thrust`), efeito solo e arrasto de rolagem.
- **Interpolação de Curvas (`curves.py`):** `interpolate_trajectory`, `interpolate_guide_path` e `simplify_path` geram trajetórias de referência suaves e referenciais ortonormais a partir de *waypoints* usando PCHIP ou splines cúbicas.
- **Suíte Sintética de Sensores (`sensors.py`):** `generate_sensor_data` e `save_sensor_data` sintetizam medições realistas de IMU (padrão 400 Hz para acelerômetro e giroscópio, com *lever arm*, desalinhamento de eixos, erro de ganho/sensibilidade cruzada, *bias random walk* e *g-sensitivity*) e GPS (padrão 1 Hz de posição/velocidade com latência, deriva de Gauss-Markov e perda de sinal em alta aceleração) em `sensors.csv` e `sensor_meta.json`.
- **Leitura de Predições e Métricas (`prediction.py`):** `load_trajectory_prediction`, `load_trajectory_prediction_from_text`, `prediction_to_payload` e `evaluate_prediction_metrics` carregam trajetórias estimadas (`.csv` ou `.json`, do disco ou via upload no navegador), normalizam referenciais `NED`/`ENU`, garantem covariâncias 3×3 simétricas definidas positivas (SPD) e calculam RMSE de posição, erro máximo, NEES médio e contenção em 1σ/2σ/3σ em relação à verdade de referência.
- **Modelos e Persistência (`models.py`, `io.py`):** Dataclasses compartilhadas (`AircraftParams`, `AircraftState`, `ControlCommand`, `ControlSchedule`, `Trajectory`) e leitura/gravação de sessões (`save_session`, `load_session`, `load_session_from_files`, `load_session_any`, `sample_trajectory_telemetry`), com suporte a sessões completas de simulação e arquivos CSV externos contendo apenas trajetória.

### Visualização e Interface em Tempo Real (`realtime.py`, `plotting.py`, `geometry.py`)
- **Aplicação Web 3D em Tempo Real (`realtime.py`, `static/realtime.html`):** `create_app` e `launch_realtime_viewer` servem um backend Starlette + WebSocket conectado a um visualizador 3D unificado em tema escuro com três modos alternáveis na própria interface (**Realtime**, **Replay** e **Validation**). Inclui controle de voo ao vivo e ajuste de parâmetros, controle determinístico de velocidade da simulação (`0.25×`–`8×`), câmera 3D Follow/Free livre de singularidade, faixa inferior com 5 instrumentos (altímetro com autoescala, horizonte/atitude, rumo, velocidade no ar e razão de subida), minimapa 2D de visão superior (com zoom, modos North-Up / Track-Up e elipse de covariância horizontal no modo Validation), gravação/reprodução de sessões e upload de sessões/predições externas pelo navegador.
- **Gráficos Estáticos e Animados (`plotting.py`, `geometry.py`):** `plot_trajectory_3d` e `plot_trajectory_animated` geram figuras 3D interativas em Plotly utilizando as malhas de aeronave e fita de `build_plane_mesh` e `build_strip_geometry`.

---

## Primeiros Passos

1. **Crie e Ative um Ambiente Virtual** (Python 3.10+):
   ```bash
   python -m venv .venv
   # Windows (PowerShell): .\.venv\Scripts\Activate.ps1
   # Windows (CMD):        .venv\Scripts\activate.bat
   # macOS / Linux:        source .venv/bin/activate
   ```
2. **Instale as Dependências**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Pasta de Dados (Opcional):** Caso tenha recebido a pasta `.data/` separadamente (contendo `sensor_data.csv` e sessões gravadas em `.data/sessions/`), coloque-a na raiz do projeto. O visualizador detecta as sessões de `.data/sessions/` automaticamente.
4. **Inicie o Visualizador Web 3D Unificado**:
   ```bash
   python main.py --mode realtime
   ```
   Abre no modo de voo 6-DOF ao vivo; alterne entre **Replay** e **Validation** a qualquer momento no painel de configuração da simulação.
5. **Reproduza uma Sessão**:
   ```bash
   python main.py --replay                         # Abre o modo Replay para escolher a sessão na interface
   python main.py --replay <nome_da_sessao>        # Pré-seleciona uma sessão salva em .data/sessions/
   python main.py --replay caminho/para/traj.csv   # Reproduz uma pasta de sessão externa ou CSV de trajetória
   ```
6. **Valide um Filtro de Kalman / Predição de Trajetória**:
   ```bash
   python main.py --validation                                             # Abre o modo Validation para carregar arquivos na interface
   python main.py --validation caminho/para/prediction.csv                 # Pré-carrega um arquivo de predição
   python main.py --validation caminho/para/prediction.csv <nome_sessao>   # Pré-carrega predição + sessão salva ou externa
   ```
7. **Gere Dados Sintéticos de IMU e GPS**:
   ```bash
   python main.py --mode sensors --session <nome_da_sessao> --seed 42
   ```
   Salva `sensors.csv` e `sensor_meta.json` dentro da pasta da sessão (ou em `.output/sensors.csv` para CSVs avulsos; use `--output` para customizar).
8. **Outros Modos de Visualização**:
   ```bash
   python main.py --mode sim        # Trajetória 6-DOF estática em Plotly
   python main.py --mode sim-anim   # Trajetória 6-DOF animada em Plotly (padrão)
   python main.py --mode curve      # Curva interpolada estática por waypoints
   python main.py --mode curve-anim # Curva interpolada animada por waypoints
   ```
   Adicione `--no-show` para gerar sem abrir automaticamente o navegador.

---

## Formato do Arquivo de Predição

O argumento `--validation` (e o carregador de predições no navegador) aceita arquivos `.csv` ou `.json` nos referenciais **ENU** (`x, y, z`) ou **NED** (`n, e, d`). Consulte [`.docs/prediction_format.md`](.docs/prediction_format.md) para a tabela completa de colunas.

- **Colunas obrigatórias no CSV:** `t`, posição (`x, y, z` ou `n, e, d`) e incerteza — covariância completa (`cov_xx, cov_yy, cov_zz, cov_xy, cov_xz, cov_yz` / `cov_nn..cov_ed`) ou desvios-padrão na diagonal (`std_x, std_y, std_z` / `std_n, std_e, std_d`).
- **Colunas opcionais no CSV:** velocidade (`vx, vy, vz` ou `vn, ve, vd`), atitude (`qw, qx, qy, qz` ou `roll_deg, pitch_deg, yaw_deg`) e um comentário `# frame: ned` / `# frame: enu` no cabeçalho (ou coluna `frame`). Sem indicação explícita, `n, e, d` assume `ned` e `x, y, z` assume `enu`.
- **Formato JSON:** objeto contendo `"t"`, `"pos"` `(N, 3)` e `"cov"` `(N, 3, 3)` ou `"std"` `(N, 3)`, além dos campos opcionais `"frame"`, `"vel"` e `"quat"`.

## Executando os Testes

```bash
python -m pytest
```
Observação: os testes dos auxiliares JavaScript do frontend em `tests/test_planesynth.py` exigem Node.js (`node`) no `PATH`.
