# Research-Brief: Liquidationskaskaden & Open Interest auf Hyperliquid

> **Startprompt für Claude Code:**
> „Lies `BRIEF_liquidation_research.md` vollständig. Arbeite die Phasen strikt der Reihe nach ab. Starte mit Phase 0 (Daten-Audit) und zeig mir den Audit-Report, bevor du Phase 1 beginnst. Halte dich an die Testregeln in Abschnitt 6 – keine Ausnahmen ohne Rückfrage."

---

## 1. Ziel

Prüfen, ob es nach **Liquidationskaskaden** (erzwungene Positionsauflösung, erkennbar an gleichzeitigem Preis- und Open-Interest-Einbruch) und nach **Hebel-Aufbau** (Preis und OI steigen stark) eine **systematisch handelbare Folgebewegung** gibt – nach Kosten, robust und außerhalb der Stichprobe.

Ergebnis darf auch sein: *„Kein Edge."* Ein sauber verworfenes Ergebnis ist ein Erfolg, ein schöngerechneter Backtest nicht.

---

## 2. Erfolgskriterien (fix – nicht während der Arbeit ändern)

Eine Hypothese gilt nur als **Kandidat**, wenn ALLE Punkte erfüllt sind:

| Kriterium | Schwelle |
|---|---|
| Anzahl Events (gepoolt über Universum, In-Sample) | ≥ 50 nach Deduplizierung |
| Anzahl Trades im Backtest | ≥ 100 über alle Coins |
| Ø Netto-Return pro Trade nach Kosten | > 0, Bootstrap-95%-KI schließt 0 aus |
| Profit Factor nach Kosten | ≥ 1,3 |
| Max. Drawdown (bei fixem Risiko pro Trade) | ≤ 20 % |
| Walk-Forward | positiv in ≥ 70 % der Fenster |
| Regime | positiv in mind. 2 von 3 Regimen (Bull / Bear / Seitwärts) |
| Parameter-Stabilität | Nachbarwerte im Grid ebenfalls positiv (Plateau, kein Einzelpeak) |
| Holdout | positiv – wird pro Hypothese **genau einmal** getestet |

**Abbruchkriterium:** Zeigt die Event-Studie (Phase 1) keinen Effekt, der nach Kosten positiv ist, wird die Hypothese verworfen – kein Weiteroptimieren.

---

## 3. Daten

### 3.1 Quellen

| Zweck | Quelle | Hinweise |
|---|---|---|
| Lange Historie Preis + OI (Hauptdatensatz für Entdeckung) | Binance USDⓈ-M Futures, öffentliche Daten-Dumps (`data.binance.vision`: Klines + tägliche `metrics`-Dateien mit OI) | Verfügbarkeit und Intervall vorab prüfen |
| Funding Binance | Binance Funding-Historie (API oder Dumps) | |
| Hyperliquid OI / Funding / Preise | S3 `hyperliquid-archive/asset_ctxs/[date].csv.lz4` (Requester Pays) | ca. monatlich aktualisiert, Lücken möglich |
| Hyperliquid Liquidationen | S3 `hl-mainnet-node-data` (Fills, Liquidations-Feld) | Format an Stichprobe prüfen, Requester Pays |
| Hyperliquid Kerzen | Info-API `candleSnapshot` | nur begrenzte Historie pro Abruf |
| Hyperliquid Funding | Info-API `fundingHistory` (paginiert) | Funding stündlich |

**Rollen der Datensätze:**
- **Binance = Entdeckung** (lange Historie, mehr Events).
- **Hyperliquid = Bestätigung** (gleiche Regeln, unverändert angewendet).

### 3.2 Universum
- BTC, ETH, SOL + die ~15 liquidesten Perps auf Hyperliquid (nach 30-Tage-Volumen).
- Nur Coins, die auf **beiden** Börsen gelistet sind.
- **Survivorship beachten:** Universum pro Zeitpunkt nach damaliger Liquidität bestimmen, nicht nach heutiger.

### 3.3 Basis-Zeitreihe
- Basisintervall **1h** (feinere Daten auf 1h aggregieren).
- Pro Coin und Stunde: `open, high, low, close, volume, oi, funding, liq_long_usd, liq_short_usd` (Liquidationen nur Hyperliquid).
- Speicherformat: Parquet, eine Datei pro Coin und Börse.

### 3.4 Phase 0 – Daten-Audit (Pflicht vor allem anderen)
Report mit:
- Abdeckung pro Coin (Start, Ende, Lücken in Stunden)
- Ausreißer-Check (OI-Sprünge > 50 % in 1h → manuell prüfen, ob Datenfehler)
- Abgleich: Preis Binance vs. Hyperliquid (Korrelation, Abweichungen)
- 5 bekannte Crash-Tage manuell gegenprüfen: Sieht man dort OI-Einbruch und Liquidationen?

---

## 4. Features

Alle Features **nur aus Daten bis zum Bar-Close** berechnen (kein Look-Ahead).

| Feature | Definition |
|---|---|
| `ret_z` | 1h-Log-Return, z-normalisiert über rollierende 30 Tage |
| `oi_chg_z` | 1h-OI-Veränderung in %, z-normalisiert über rollierende 30 Tage |
| `oi_chg_4h` | OI-Veränderung über 4h in % |
| `funding_z` | Funding, z-normalisiert über rollierende 30 Tage |
| `liq_z` | Liquidationsvolumen (USD), z-normalisiert (nur Hyperliquid) |
| `vol_regime` | realisierte Volatilität 7d vs. 90d (hoch/normal/niedrig) |
| `trend_regime` | Preis vs. 200-Tage-MA (über/unter) |

**Liquidations-Proxy** (für Binance-Historie ohne Liquidationsdaten): starker Preis-Move + gleichzeitiger OI-Einbruch.

---

## 5. Hypothesen

Richtung wird **nicht vorausgesetzt** – die Event-Studie entscheidet, ob Reversal oder Fortsetzung.

### H1 – Long-Liquidationskaskade
- **Event:** `ret_z ≤ −k` UND `oi_chg_z ≤ −k`
- **Erwartung:** teilweise Erholung in den folgenden 4–24h
- **Begründung:** Erzwungene Verkäufe drücken den Preis unter den fairen Wert; nach Ende der Kaskade fehlt der Verkaufsdruck.

### H2 – Short-Squeeze
- **Event:** `ret_z ≥ +k` UND `oi_chg_z ≤ −k`
- **Erwartung:** teilweise Rückgabe des Anstiegs
- **Separat von H1 testen** – Long- und Short-Seite verhalten sich in Krypto oft asymmetrisch.

### H3 – Hebel-Aufbau
- **Event:** `ret_z ≥ +k` UND `oi_chg_4h` im obersten 5 %-Quantil UND `funding_z ≥ +k`
- **Erwartung:** erhöhte Wahrscheinlichkeit eines Rücksetzers in 24–72h
- **Begründung:** Überhebelte Longs sind Futter für die nächste Kaskade.
- Spiegelbildlich für Shorts (H3b).

### H4 – Funding-Filter auf H1/H2
- H1/H2 nur, wenn Funding vor dem Event extrem war (`|funding_z| ≥ 2` in Richtung der liquidierten Seite)
- **Begründung:** Einseitig positionierter Markt → größere, „sauberere" Kaskade.

### H5 – Bestätigung vs. direkter Einstieg (Ausführungsvariante für H1/H2)
- Variante A: Einstieg am Open der nächsten Kerze
- Variante B: Einstieg erst, wenn eine Folgekerze in Reversal-Richtung schließt

---

## 6. Testprotokoll

### 6.1 Datenaufteilung
- **Holdout:** die letzten 6 Monate – **nicht anfassen** bis Phase 3.
- **Walk-Forward:** rollierende Fenster, 12 Monate Train / 3 Monate Test.

### 6.2 Phase 1 – Event-Studie (vor jedem Backtest)
Für jede Hypothese:
1. Events finden, **Deduplizierung:** Cooldown 24h pro Coin (überlappende Events zählen als eines).
2. Forward-Returns nach 1h, 4h, 8h, 24h, 72h messen.
3. Vergleich mit **Baseline:** zufällige Zeitpunkte im gleichen Volatilitätsregime.
4. Bootstrap-Konfidenzintervalle (≥ 5.000 Ziehungen, Block-Bootstrap wegen Autokorrelation).
5. Ergebnisse getrennt nach Coin-Gruppe (BTC/ETH vs. Rest) und Regime.
6. Chart: mittlerer kumulativer Return-Pfad nach Event mit KI-Band.

→ Nur Hypothesen mit positivem Netto-Effekt gehen in Phase 2.

### 6.3 Phase 2 – Strategie-Backtest
- **Kleines Parameter-Grid**, z. B.:
  - `k ∈ {2, 2.5, 3}`
  - Haltedauer ∈ {4h, 8h, 24h}
  - Einstieg ∈ {A, B}
  - → 18 Kombinationen pro Hypothese
- Exits: Zeit-Exit als Basis; optional Stop bei 2× ATR. Keine optimierten Take-Profits.
- Positionsgröße: fixes Risiko pro Trade (z. B. 1 % bei Stop-Abstand), max. 3 gleichzeitige Positionen.
- **Trial-Zähler:** Jede getestete Kombination wird im Logbuch gezählt.

### 6.4 Phase 3 – Holdout
- Nur die **eine** finale Konfiguration pro Hypothese, die in Phase 2 alle Kriterien erfüllt.
- Einmal testen. Ergebnis wird so akzeptiert, wie es ist.

### 6.5 Phase 4 – Bestätigung auf Hyperliquid + Paper-Trading
- Gleiche Regeln unverändert auf Hyperliquid-Daten anwenden.
- Danach mind. 4 Wochen Paper-Trading mit Live-Signalen, bevor echtes Kapital fließt.

---

## 7. Kostenmodell (in jedem Backtest Pflicht)

| Kosten | Default | Hinweis |
|---|---|---|
| Taker-Gebühr Hyperliquid | 0,045 % pro Seite | aktuelle Gebührenstufe in den HL-Docs prüfen |
| Slippage | 0,05 % (BTC/ETH), 0,15 % (Rest) | in Kaskaden-Events × 2 ansetzen |
| Funding | tatsächliches stündliches Funding während der Haltedauer | |

**Sensitivität:** Jede Kandidaten-Strategie zusätzlich mit doppelten Kosten rechnen. Bricht sie dann zusammen, ist der Edge zu dünn.

---

## 8. Hypothesen-Logbuch

Datei `research/hypotheses.csv`, eine Zeile pro getesteter Hypothese/Variante:

```
id,datum,hypothese,begruendung,datensatz,phase,anzahl_trials,events_is,netto_return_is,ki_95_is,pf_is,walkforward_quote,holdout_ergebnis,status,notiz
```

`status ∈ {offen, verworfen, kandidat, live_paper}`

Verworfene Hypothesen **nicht löschen** – sie verhindern, dass dieselbe Idee später nochmal getestet wird.

---

## 9. Projektstruktur

```
research/
  data/
    raw/            # Original-Downloads, unverändert
    processed/      # 1h-Parquet pro Coin/Börse
  src/
    fetch_*.py      # ein Skript pro Datenquelle
    features.py
    events.py       # Event-Erkennung + Deduplizierung
    event_study.py
    backtest.py     # inkl. Kostenmodell
    walkforward.py
  reports/
    00_data_audit.md
    H1_event_study.md
    ...
  hypotheses.csv
```

Pro Phase ein kurzer Markdown-Report: Was getestet, Zahlen, Charts, Entscheidung (weiter / verwerfen) mit Begründung.

---

## 10. Verboten

- Holdout ansehen oder darauf optimieren
- Parameter nachträglich anpassen, nachdem ein Test schlecht war, ohne es als neuen Trial zu zählen
- Features mit Daten nach Bar-Close
- Hypothesen-Logik ändern, weil der Backtest besser aussieht, ohne neue Begründung im Logbuch
- Backtests ohne Kosten zeigen
- Einzelne Coins herauspicken, auf denen es „funktioniert"
