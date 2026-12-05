"""Perfiles y puntuación del XI compartidos por los dashboards."""

import numpy as np


RADAR_BY_POS = {
    "G": {
        "Atajadas/90":    "saves_per90",    # volumen — cuánto trabaja
        "Despejes/90":    "clr_per90",      # salidas activas
        "% Pases":        "pass_acc_pct",   # juego corto
        "% Pases largos": "long_ball_pct",  # distribución larga
        "Recuperac./90":  "rec_per90",      # pressing / salida al balón
        "+/-/90":         "pm_per90",
    },
    "D": {
        "% Tackles":      "tackle_acc_pct", # efectividad en entradas
        "% Duelos":       "duel_win_pct",   # dominio físico total
        "Interc./90":     "int_per90",      # lectura de juego
        "Despejes/90":    "clr_per90",      # trabajo de zona
        "% Pases":        "pass_acc_pct",   # calidad en salida
        "+/-/90":         "pm_per90",
    },
    "M": {
        "% Pases":        "pass_acc_pct",   # precisión general
        "Pases clave/90": "kp_per90",       # creatividad / último pase
        "Gr. ocasiones/90":"bcc_per90",     # generación de peligro real
        "% Centros":      "cross_acc_pct",  # calidad de centros
        "% Duelos":       "duel_win_pct",   # disputa del balón
        "+/-/90":         "pm_per90",
    },
    "F": {
        "Goles/90":       "g_per90",
        "% Conversión":   "conv_rate",      # efectividad goleadora
        "% Al arco":      "sot_rate",       # precisión de remate
        "Asist./90":      "a_per90",        # generación para compañeros
        "% Regates":      "dribble_win_pct",# desequilibrio individual
        "+/-/90":         "pm_per90",
    },
    "?": {
        "Goles/90":       "g_per90",
        "Asist./90":      "a_per90",
        "% Pases":        "pass_acc_pct",
        "% Duelos":       "duel_win_pct",
        "Recuperac./90":  "rec_per90",
        "+/-/90":         "pm_per90",
    },
}


def championship_score(row):
    minutes_score = min(float(row.get("minutes") or 0), 900) / 900
    pm_score = np.clip(float(row.get("pm_per90") or 0), -1.5, 1.8)
    duel_score = np.clip(float(row.get("duel_win_pct") or 45), 0, 75) / 100
    rec_score = np.clip(float(row.get("rec_per90") or 0), 0, 9)
    ga_score = np.clip(float(row.get("ga_per90") or 0), 0, 2.5)
    kp_score = np.clip(float(row.get("kp_per90") or 0), 0, 4)
    saves_score = np.clip(float(row.get("saves_per90") or 0), 0, 6)
    defensive_score = np.clip(float(row.get("int_per90") or 0) + float(row.get("clr_per90") or 0), 0, 12)
    goals_score = np.clip(float(row.get("g_per90") or 0), 0, 1.2)
    position = row.get("position")
    if position == "G":
        return pm_score * 0.24 + saves_score * 0.14 + minutes_score * 0.34 + duel_score * 0.08 - ga_score * 0.06
    if position == "D":
        return pm_score * 0.26 + defensive_score * 0.08 + duel_score * 0.18 + rec_score * 0.05 + minutes_score * 0.26
    if position == "M":
        return pm_score * 0.24 + kp_score * 0.08 + rec_score * 0.07 + duel_score * 0.13 + minutes_score * 0.24 + ga_score * 0.08
    if position == "F":
        return pm_score * 0.20 + goals_score * 0.23 + ga_score * 0.12 + kp_score * 0.07 + minutes_score * 0.20
    return pm_score * 0.25 + minutes_score * 0.25
