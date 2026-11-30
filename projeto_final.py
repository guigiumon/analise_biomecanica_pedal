# Dependências necessárias (com o .venv ativo no terminal):
# pip install ultralytics opencv-python numpy pandas scipy matplotlib

import os
from pathlib import Path
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

kps = {
    "Nariz": 0,
    "Olho Esquerdo": 1,
    "Olho Direito": 2,
    "Orelha Esquerda": 3,
    "Orelha Direita": 4,
    "Ombro Esquerdo": 5,
    "Ombro Direito": 6,
    "Cotovelo Esquerdo": 7,
    "Cotovelo Direito": 8,
    "Punho Esquerdo": 9,
    "Punho Direito": 10,
    "Quadril Esquerdo": 11,
    "Quadril Direito": 12,
    "Joelho Esquerdo": 13,
    "Joelho Direito": 14,
    "Tornozelo Esquerdo": 15,
    "Tornozelo Direito": 16,
}

PERNAS_KPS = {
    "direito": {
        "quadril": kps["Quadril Direito"],
        "joelho": kps["Joelho Direito"],
        "tornozelo": kps["Tornozelo Direito"],
    },
    "esquerdo": {
        "quadril": kps["Quadril Esquerdo"],
        "joelho": kps["Joelho Esquerdo"],
        "tornozelo": kps["Tornozelo Esquerdo"],
    },
    "traseira": {
        "quadril": kps["Quadril Esquerdo"],
        "joelho": kps["Joelho Esquerdo"],
        "tornozelo": kps["Tornozelo Esquerdo"],
    },
}

CLASSES = ["baixo", "ideal", "alto"]


def selecionar_pessoa_principal(results, conf_minima: float = 0.35) -> int | None:
    """Foca automaticamente na pessoa com maior área de detecção no frame."""
    res = results[0]
    if res.keypoints is None or len(res.keypoints.xy) == 0:
        return None

    num_pessoas = len(res.keypoints.xy)
    if res.boxes is None or len(res.boxes) == 0:
        return 0 if num_pessoas > 0 else None

    boxes_xywh = res.boxes.xywh.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()

    validos = np.where(confs >= conf_minima)[0]
    if len(validos) == 0:
        return None

    areas = boxes_xywh[validos, 2] * boxes_xywh[validos, 3]
    return int(validos[int(np.argmax(areas))])


def calcular_angulo_joelho(quadril: np.ndarray, joelho: np.ndarray, tornozelo: np.ndarray) -> float:
    u = quadril.astype(np.float32) - joelho.astype(np.float32)
    v = tornozelo.astype(np.float32) - joelho.astype(np.float32)

    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)
    if norm_u < 1e-6 or norm_v < 1e-6:
        return np.nan

    cos_theta = np.clip(np.dot(u, v) / (norm_u * norm_v), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def classificar_por_regra(angulo_extensao: float) -> tuple[str, int]:
    """Classifica a altura do selim pela extensão máxima do joelho (ideal: 140° a 150°)."""
    if angulo_extensao < 140.0:
        return "baixo", 0
    if angulo_extensao <= 150.0:
        return "ideal", 1
    return "alto", 2


def corrigir_angulo_por_quadris(
    angulo_graus: float,
    razao_quadril: float,
    r_ref: float = 0.25,
    ganho_graus: float = 20.0,
    max_correcao_graus: float = 10.0,
) -> tuple[float, float]:
    """
    Ajusta o ângulo do joelho com base na razão dist_quadris_px / comp_coxa_px.
    Retorna (angulo_corrigido, delta_correcao).
    """
    if np.isnan(angulo_graus):
        return np.nan, 0.0
    if np.isnan(razao_quadril) or razao_quadril <= r_ref:
        return float(angulo_graus), 0.0

    excesso = razao_quadril - r_ref
    delta = float(np.clip(excesso * ganho_graus, 0.0, max_correcao_graus))
    return float(angulo_graus + delta), delta


def salvar_imagem_extremos(
    historico_frames: list[tuple[float, np.ndarray]],
    nome_video: str,
    lado_norm: str,
    caminho_saida: Path,
) -> None:
    if not historico_frames:
        return

    angulos_ref = [item[0] for item in historico_frames]
    idx_menor_ang = int(np.argmin(angulos_ref))
    idx_maior_ang = int(np.argmax(angulos_ref))

    selecionados = [
        (f"Maior flexão (min: {historico_frames[idx_menor_ang][0]:.1f}°)", historico_frames[idx_menor_ang][1]),
        (f"Menor flexão / Extensão (max: {historico_frames[idx_maior_ang][0]:.1f}°)", historico_frames[idx_maior_ang][1]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (titulo, img) in zip(axes, selecionados):
        ax.imshow(img)
        ax.set_title(titulo, fontsize=9)
        ax.axis("off")

    plt.suptitle(f"Extremos do joelho ({lado_norm}): {nome_video}", fontsize=10)
    plt.tight_layout()
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(caminho_saida, dpi=150)
    plt.close(fig)


def gerar_graficos_ciclos_video(
    df_video: pd.DataFrame,
    nome_video: str,
    pasta_saida: Path,
    veredito: str | None = None,
) -> None:
    if df_video.empty:
        return

    stem = Path(nome_video).stem
    ciclos = df_video["numero_ciclo"].to_numpy()
    bruto = df_video["extensao_max_graus"].to_numpy()
    corrigido = (
        df_video["extensao_max_corrigida_graus"].to_numpy()
        if "extensao_max_corrigida_graus" in df_video.columns
        else bruto
    )

    pasta_saida.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.axhspan(140.0, 150.0, color="green", alpha=0.14, label="Faixa ideal (140°–150°)")
    ax.axhline(140.0, color="green", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axhline(150.0, color="green", linestyle="--", linewidth=1.0, alpha=0.7)

    ax.plot(ciclos, bruto, marker="o", linestyle="--", color="#555555", label="Ângulo bruto (°)")
    if not np.allclose(bruto, corrigido, equal_nan=True):
        ax.plot(ciclos, corrigido, marker="s", linewidth=2.0, color="#1f77b4", label="Ângulo corrigido (°)")

    titulo = f"Extensão máxima por ciclo — {nome_video}"
    if veredito:
        titulo += f" | Veredito: {veredito.upper()}"

    ax.set_title(titulo, fontsize=10)
    ax.set_xlabel("Ciclo de pedalada")
    ax.set_ylabel("Ângulo do joelho (°)")
    ax.set_xticks(ciclos)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(pasta_saida / f"{stem}_extensao_ciclos.png", dpi=150)
    plt.close(fig)


def processar_video_colab(
    caminho_video: str,
    model: YOLO,
    caminho_saida_mp4: str | None = None,
    caminho_img_extremos: str | None = None,
    conf_kp_minima: float = 0.5,
    conf_traseira_minima: float = 0.25,
    lado: str = "direito",
) -> tuple[list[float], list[float], list[float], float]:
    lado_norm = lado.lower().strip()
    if lado_norm not in PERNAS_KPS:
        raise ValueError("O parâmetro 'lado' deve ser 'direito', 'esquerdo' ou 'traseira'.")

    indices_prin = PERNAS_KPS[lado_norm]
    idx_q = indices_prin["quadril"]
    idx_j = indices_prin["joelho"]
    idx_t = indices_prin["tornozelo"]

    lado_oposto = "traseira" if lado_norm == "direito" else "direito"
    indices_tras = PERNAS_KPS[lado_oposto]
    idx_q_tras = indices_tras["quadril"]
    idx_j_tras = indices_tras["joelho"]
    idx_t_tras = indices_tras["tornozelo"]

    idx_q_dir = kps["Quadril Direito"]
    idx_q_esq = kps["Quadril Esquerdo"]

    cap = cv2.VideoCapture(caminho_video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0:
        fps = 30.0

    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if caminho_saida_mp4 is not None:
        os.makedirs(os.path.dirname(caminho_saida_mp4) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(caminho_saida_mp4, fourcc, fps, (largura, altura))

    angulos_joelho: list[float] = []
    dists_quadris_px: list[float] = []
    razoes_quadril: list[float] = []
    historico_frames: list[tuple[float, np.ndarray]] = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)
        annotated_frame = frame.copy()

        idx_pessoa = selecionar_pessoa_principal(results)
        if idx_pessoa is not None:
            kp_xy = results[0].keypoints.xy[idx_pessoa].cpu().numpy()
            kp_conf = (
                results[0].keypoints.conf[idx_pessoa].cpu().numpy()
                if results[0].keypoints.conf is not None
                else np.ones(len(kp_xy), dtype=np.float32)
            )

            p_quadril = kp_xy[idx_q]
            p_joelho = kp_xy[idx_j]
            p_tornozelo = kp_xy[idx_t]

            confs_ok = (
                kp_conf[idx_q] >= conf_kp_minima
                and kp_conf[idx_j] >= conf_kp_minima
                and kp_conf[idx_t] >= conf_kp_minima
            )
            coords_ok = (
                np.all(p_quadril > 0)
                and np.all(p_joelho > 0)
                and np.all(p_tornozelo > 0)
            )

            # Detecção da perna traseira 
            p_q_tras = kp_xy[idx_q_tras]
            p_j_tras = kp_xy[idx_j_tras]
            p_t_tras = kp_xy[idx_t_tras]
            tras_ok = (
                kp_conf[idx_q_tras] >= conf_traseira_minima
                and kp_conf[idx_j_tras] >= conf_traseira_minima
                and kp_conf[idx_t_tras] >= conf_traseira_minima
                and np.all(p_q_tras > 0)
                and np.all(p_j_tras > 0)
                and np.all(p_t_tras > 0)
            )
            if tras_ok:
                qt_pt = tuple(p_q_tras.astype(np.int32))
                jt_pt = tuple(p_j_tras.astype(np.int32))
                tt_pt = tuple(p_t_tras.astype(np.int32))
                cv2.line(annotated_frame, qt_pt, jt_pt, (200, 180, 0), 1)
                cv2.line(annotated_frame, jt_pt, tt_pt, (200, 180, 0), 1)
                cv2.circle(annotated_frame, qt_pt, 4, (200, 180, 0), -1)
                cv2.circle(annotated_frame, jt_pt, 4, (200, 180, 0), -1)
                cv2.circle(annotated_frame, tt_pt, 4, (200, 180, 0), -1)

            # Distância aparente entre Quadril Direito e Quadril Esquerdo
            p_qd = kp_xy[idx_q_dir]
            p_qe = kp_xy[idx_q_esq]
            quadris_ok = (
                kp_conf[idx_q_dir] >= conf_kp_minima
                and kp_conf[idx_q_esq] >= conf_traseira_minima
                and np.all(p_qd > 0)
                and np.all(p_qe > 0)
            )
            dist_quadris = float(np.linalg.norm(p_qd - p_qe)) if quadris_ok else np.nan
            if quadris_ok and not np.isnan(dist_quadris):
                qd_pt = tuple(p_qd.astype(np.int32))
                qe_pt = tuple(p_qe.astype(np.int32))
                cv2.line(annotated_frame, qd_pt, qe_pt, (255, 0, 255), 2)

            if confs_ok and coords_ok:
                angulo = calcular_angulo_joelho(p_quadril, p_joelho, p_tornozelo)
                if not np.isnan(angulo):
                    comp_coxa = float(np.linalg.norm(p_quadril - p_joelho))
                    razao_q = (
                        float(dist_quadris / comp_coxa)
                        if (not np.isnan(dist_quadris) and comp_coxa > 1e-6)
                        else np.nan
                    )

                    angulos_joelho.append(angulo)
                    dists_quadris_px.append(dist_quadris)
                    razoes_quadril.append(razao_q)

                    q_pt = tuple(p_quadril.astype(np.int32))
                    j_pt = tuple(p_joelho.astype(np.int32))
                    t_pt = tuple(p_tornozelo.astype(np.int32))

                    cv2.line(annotated_frame, q_pt, j_pt, (0, 255, 255), 2)
                    cv2.line(annotated_frame, j_pt, t_pt, (0, 255, 255), 2)
                    cv2.circle(annotated_frame, q_pt, 5, (255, 255, 0), -1)
                    cv2.circle(annotated_frame, j_pt, 6, (255, 0, 0), -1)
                    cv2.circle(annotated_frame, t_pt, 5, (0, 255, 0), -1)

                    info_q = f" | rQ:{razao_q:.2f}" if not np.isnan(razao_q) else ""
                    texto = f"Joelho ({lado_norm[0].upper()}): {angulo:.1f} deg{info_q}"
                    tx = min(max(j_pt[0] + 10, 10), largura - 270)
                    ty = min(max(j_pt[1] - 10, 25), altura - 10)
                    cv2.rectangle(annotated_frame, (tx - 4, ty - 18), (tx + 255, ty + 6), (0, 0, 0), -1)
                    cv2.putText(
                        annotated_frame,
                        texto,
                        (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (0, 255, 0),
                        2,
                    )

                    if caminho_img_extremos is not None:
                        rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                        historico_frames.append((float(angulo), rgb))

        if writer is not None:
            writer.write(annotated_frame)

    cap.release()
    if writer is not None:
        writer.release()

    if caminho_img_extremos is not None and historico_frames:
        salvar_imagem_extremos(
            historico_frames=historico_frames,
            nome_video=Path(caminho_video).name,
            lado_norm=lado_norm,
            caminho_saida=Path(caminho_img_extremos),
        )

    return angulos_joelho, dists_quadris_px, razoes_quadril, float(fps)


def extrair_ciclos_analise(
    angulos: list[float],
    dists_quadris_px: list[float] | None = None,
    razoes_quadril: list[float] | None = None,
    fps: float = 30.0,
    video_nome: str = "",
    lado: str = "direito",
    prominence: float = 15.0,
    min_seg_ciclo: float = 0.5,
    r_ref: float = 0.25,
    ganho_graus: float = 20.0,
    max_correcao_graus: float = 10.0,
) -> list[dict]:
    serie = pd.Series(angulos, dtype=np.float32).interpolate().bfill().ffill().to_numpy()
    if len(serie) < 10:
        return []

    if dists_quadris_px is not None and len(dists_quadris_px) == len(angulos):
        s_quadris = pd.Series(dists_quadris_px, dtype=np.float32)
        validas_q = float(s_quadris.notna().mean())
        quadris_interp = s_quadris.interpolate().bfill().ffill().to_numpy()
    else:
        validas_q = 0.0
        quadris_interp = np.full(len(serie), np.nan, dtype=np.float32)

    if razoes_quadril is not None and len(razoes_quadril) == len(angulos):
        s_razao = pd.Series(razoes_quadril, dtype=np.float32)
        razao_interp = s_razao.interpolate().bfill().ffill().to_numpy()
    else:
        razao_interp = np.full(len(serie), np.nan, dtype=np.float32)

    kernel = np.ones(5, dtype=np.float32) / 5.0
    suavizada = np.convolve(serie, kernel, mode="same")

    min_distancia = max(1, int(min_seg_ciclo * fps))
    vales, _ = find_peaks(-suavizada, distance=min_distancia, prominence=prominence)

    registros = []
    for i in range(len(vales) - 1):
        trecho = suavizada[vales[i] : vales[i + 1] + 1]
        if len(trecho) < 5:
            continue

        ang_max = float(np.max(trecho))
        ang_min = float(np.min(trecho))
        amplitude = ang_max - ang_min

        trecho_q = quadris_interp[vales[i] : vales[i + 1] + 1]
        dist_q_ciclo = float(np.nanmean(trecho_q)) if not np.all(np.isnan(trecho_q)) else np.nan

        trecho_r = razao_interp[vales[i] : vales[i + 1] + 1]
        razao_ciclo = float(np.nanmean(trecho_r)) if not np.all(np.isnan(trecho_r)) else np.nan

        ang_max_corr, delta_corr = corrigir_angulo_por_quadris(
            angulo_graus=ang_max,
            razao_quadril=razao_ciclo,
            r_ref=r_ref,
            ganho_graus=ganho_graus,
            max_correcao_graus=max_correcao_graus,
        )
        pred_nome, pred_id = classificar_por_regra(ang_max_corr)

        registros.append({
            "arquivo_video": video_nome,
            "lado_perna": lado,
            "numero_ciclo": i + 1,
            "extensao_max_graus": round(ang_max, 2),
            "correcao_graus": round(delta_corr, 2),
            "extensao_max_corrigida_graus": round(ang_max_corr, 2),
            "flexao_min_graus": round(ang_min, 2),
            "amplitude_graus": round(amplitude, 2),
            "dist_quadris_px": round(dist_q_ciclo, 2) if not np.isnan(dist_q_ciclo) else np.nan,
            "razao_quadril_coxa": round(razao_ciclo, 3) if not np.isnan(razao_ciclo) else np.nan,
            "quadris_detectados_frac": round(validas_q, 2),
            "diagnostico_ciclo": pred_nome,
            "diagnostico_id": pred_id,
        })

    return registros


def gerar_veredito_por_video(df_ciclos: pd.DataFrame) -> pd.DataFrame:
    """Consolida os ciclos de cada vídeo e emite um veredito final de altura do banco."""
    if len(df_ciclos) == 0:
        return pd.DataFrame(
            columns=[
                "arquivo_video",
                "lado_perna",
                "total_ciclos",
                "extensao_media_bruta_graus",
                "correcao_media_graus",
                "extensao_media_graus",
                "extensao_mediana_graus",
                "dist_quadris_media_px",
                "razao_quadril_media",
                "quadris_detectados_frac",
                "pct_baixo",
                "pct_ideal",
                "pct_alto",
                "veredito_banco",
            ]
        )

    col_ang = (
        "extensao_max_corrigida_graus"
        if "extensao_max_corrigida_graus" in df_ciclos.columns
        else "extensao_max_graus"
    )

    resumos = []
    for nome_video, grupo in df_ciclos.groupby("arquivo_video", sort=False):
        total = len(grupo)
        contagens = grupo["diagnostico_ciclo"].value_counts()

        pct_baixo = round((contagens.get("baixo", 0) / total) * 100, 1)
        pct_ideal = round((contagens.get("ideal", 0) / total) * 100, 1)
        pct_alto = round((contagens.get("alto", 0) / total) * 100, 1)

        max_votos = contagens.max()
        empatados = [c for c, qtd in contagens.items() if qtd == max_votos]
        if len(empatados) == 1:
            veredito = empatados[0]
        else:
            media_ext = float(grupo[col_ang].mean())
            veredito, _ = classificar_por_regra(media_ext)

        lado_video = grupo["lado_perna"].iloc[0] if "lado_perna" in grupo.columns else "direito"
        bruta_media = (
            round(float(grupo["extensao_max_graus"].mean()), 2)
            if "extensao_max_graus" in grupo.columns
            else np.nan
        )
        corr_media = (
            round(float(grupo["correcao_graus"].mean()), 2)
            if "correcao_graus" in grupo.columns
            else 0.0
        )
        dist_q_media = (
            round(float(grupo["dist_quadris_px"].mean()), 2)
            if "dist_quadris_px" in grupo.columns and not grupo["dist_quadris_px"].isna().all()
            else np.nan
        )
        razao_q_media = (
            round(float(grupo["razao_quadril_coxa"].mean()), 3)
            if "razao_quadril_coxa" in grupo.columns and not grupo["razao_quadril_coxa"].isna().all()
            else np.nan
        )
        frac_q = (
            round(float(grupo["quadris_detectados_frac"].mean()), 2)
            if "quadris_detectados_frac" in grupo.columns
            else np.nan
        )

        resumos.append({
            "arquivo_video": nome_video,
            "lado_perna": lado_video,
            "total_ciclos": total,
            "extensao_media_bruta_graus": bruta_media,
            "correcao_media_graus": corr_media,
            "extensao_media_graus": round(float(grupo[col_ang].mean()), 2),
            "extensao_mediana_graus": round(float(grupo[col_ang].median()), 2),
            "dist_quadris_media_px": dist_q_media,
            "razao_quadril_media": razao_q_media,
            "quadris_detectados_frac": frac_q,
            "pct_baixo": pct_baixo,
            "pct_ideal": pct_ideal,
            "pct_alto": pct_alto,
            "veredito_banco": veredito,
        })

    return pd.DataFrame(resumos)


def analisar_videos(
    pasta_videos: str,
    caminho_csv_ciclos: str = "analise_ciclos.csv",
    caminho_csv_vereditos: str = "veredito_videos.csv",
    model_path: str = "yolo11s-pose.pt",
    pasta_videos_saida: str | None = None,
    pasta_imagens_saida: str = "imagens_saida",
    conf_kp_minima: float = 0.5,
    conf_traseira_minima: float = 0.25,
    lado: str = "direito",
    r_ref: float = 0.25,
    ganho_graus: float = 20.0,
    max_correcao_graus: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analisa os vídeos de uma pasta, aplica correção angular e salva imagens de diagnóstico."""
    lado_norm = lado.lower().strip()
    if lado_norm not in PERNAS_KPS:
        raise ValueError("O parâmetro 'lado' deve ser 'direito', 'esquerdo' ou 'traseira'.")

    model = YOLO(model_path)
    extensoes = {".mp4", ".avi", ".mov", ".mkv"}

    pasta = Path(pasta_videos)
    if not pasta.exists():
        raise FileNotFoundError(f"Pasta de vídeos não encontrada: {pasta_videos}")

    arquivos = sorted(
        [p for p in pasta.rglob("*") if p.is_file() and p.suffix.lower() in extensoes]
    )

    img_dir = Path(pasta_imagens_saida)
    todas_linhas = []

    for arq in arquivos:
        saida_mp4 = None
        if pasta_videos_saida is not None:
            saida_mp4 = str(Path(pasta_videos_saida) / f"anotado_{arq.name}")

        img_extremos = str(img_dir / f"extremos_{arq.stem}.png")

        angulos, dists_quadris_px, razoes_quadril, fps = processar_video_colab(
            caminho_video=str(arq),
            model=model,
            caminho_saida_mp4=saida_mp4,
            caminho_img_extremos=img_extremos,
            conf_kp_minima=conf_kp_minima,
            conf_traseira_minima=conf_traseira_minima,
            lado=lado_norm,
        )
        linhas_video = extrair_ciclos_analise(
            angulos=angulos,
            dists_quadris_px=dists_quadris_px,
            razoes_quadril=razoes_quadril,
            fps=fps,
            video_nome=arq.name,
            lado=lado_norm,
            r_ref=r_ref,
            ganho_graus=ganho_graus,
            max_correcao_graus=max_correcao_graus,
        )
        print(f"{arq.name} [{lado_norm}]: {len(linhas_video)} ciclos analisados")
        todas_linhas.extend(linhas_video)

    df_ciclos = pd.DataFrame(todas_linhas)
    os.makedirs(os.path.dirname(caminho_csv_ciclos) or ".", exist_ok=True)
    df_ciclos.to_csv(caminho_csv_ciclos, index=False)

    df_vereditos = gerar_veredito_por_video(df_ciclos)
    os.makedirs(os.path.dirname(caminho_csv_vereditos) or ".", exist_ok=True)
    df_vereditos.to_csv(caminho_csv_vereditos, index=False)

    if len(df_ciclos) > 0:
        vereditos_map = (
            dict(zip(df_vereditos["arquivo_video"], df_vereditos["veredito_banco"]))
            if len(df_vereditos) > 0
            else {}
        )
        for nome_video, grupo in df_ciclos.groupby("arquivo_video", sort=False):
            gerar_graficos_ciclos_video(
                df_video=grupo,
                nome_video=str(nome_video),
                pasta_saida=img_dir,
                veredito=vereditos_map.get(nome_video),
            )

    print("\n=== VEREDITO FINAL POR VÍDEO ===")
    if len(df_vereditos) > 0:
        for _, row in df_vereditos.iterrows():
            print(
                f"- {row['arquivo_video']} ({row['lado_perna']}): banco {row['veredito_banco'].upper()} "
                f"(bruto: {row['extensao_media_bruta_graus']}° | +{row['correcao_media_graus']}° -> "
                f"corrigido: {row['extensao_media_graus']}° | rQ: {row['razao_quadril_media']} | "
                f"ciclos: {row['total_ciclos']} | baixo {row['pct_baixo']}% / ideal {row['pct_ideal']}% / alto {row['pct_alto']}%)"
            )
    else:
        print("Nenhum ciclo válido encontrado nos vídeos.")

    return df_ciclos, df_vereditos


if __name__ == "__main__":
    df_ciclos, df_vereditos = analisar_videos(
        pasta_videos="videos",
        caminho_csv_ciclos="analise_ciclos.csv",
        caminho_csv_vereditos="veredito_videos.csv",
        model_path="yolo11s-pose.pt",
        pasta_imagens_saida="imagens_saida",
        lado="direito",
        r_ref=0.1,
        ganho_graus=20.0,
        max_correcao_graus=10.0,
    )

    print("\n=== TABELA DE VEREDITOS ===")
    print(df_vereditos.to_string(index=False))