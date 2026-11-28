//
//  ContentView.swift
//  ValorantMatchForecaster
//
//  Created by Amadeus on 16/09/26.
//

import SwiftUI

struct ContentView: View {
    private let service = CoreMLServices()

    @State private var teamA: String = CoreMLServices.teamNames[0]
    @State private var teamB: String = CoreMLServices.teamNames[1]
    @State private var map: String = CoreMLServices.mapNames[0]
    @State private var year: Int = 2024
    @State private var tournamentTier: Int = 1

    @State private var prediction: PredictionResult?
    @State private var errorMessage: String?

    private var sameTeamSelected: Bool { teamA == teamB }

    var body: some View {
        NavigationStack {
            Form {
                Section("Match Setup") {
                    Picker("Team A", selection: $teamA) {
                        ForEach(CoreMLServices.teamNames, id: \.self) { Text($0).tag($0) }
                    }
                    Picker("Team B", selection: $teamB) {
                        ForEach(CoreMLServices.teamNames, id: \.self) { Text($0).tag($0) }
                    }
                    Picker("Map", selection: $map) {
                        ForEach(CoreMLServices.mapNames, id: \.self) { Text($0).tag($0) }
                    }
                    Stepper("Year: \(year)", value: $year, in: 2020...2026)
                    Stepper("Tournament Tier: \(tournamentTier)", value: $tournamentTier, in: 1...5)
                }

                if sameTeamSelected {
                    Section {
                        Text("Team A and Team B must be different.")
                            .foregroundStyle(.orange)
                    }
                }

                Section {
                    Button("Run Prediction") {
                        runPrediction()
                    }
                    .disabled(sameTeamSelected)
                }

                if let errorMessage {
                    Section("Error") {
                        Text(errorMessage)
                            .foregroundStyle(.red)
                    }
                }

                if let prediction {
                    Section("Model Output") {
                        if prediction.values.isEmpty {
                            Text("Model returned no output.")
                                .foregroundStyle(.secondary)
                        } else {
                            PredictionBarChart(teamA: prediction.teamA, teamB: prediction.teamB, values: prediction.values)
                        }
                    }
                }
            }
            .navigationTitle("Model Test Harness")
        }
    }

    private func runPrediction() {
        errorMessage = nil
        do {
            let values = try service.predict(teamA: teamA, teamB: teamB, map: map, year: year, tournamentTier: tournamentTier)
            prediction = PredictionResult(teamA: teamA, teamB: teamB, values: values)
        } catch {
            prediction = nil
            errorMessage = "\(error)"
        }
    }
}

/// The matchup a prediction was run for, kept alongside its output so labels stay correct
/// even if the pickers change after the prediction runs.
private struct PredictionResult {
    let teamA: String
    let teamB: String
    let values: [Double]
}

/// A minimal horizontal bar chart displaying the model's 9 labeled score predictions.
private struct PredictionBarChart: View {
    let teamA: String
    let teamB: String
    let values: [Double]

    private var maxValue: Double { max(values.max() ?? 0, 0.0001) }
    private var labels: [String] { CoreMLServices.outputLabels(teamA: teamA, teamB: teamB) }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ForEach(Array(values.enumerated()), id: \.offset) { index, value in
                VStack(alignment: .leading, spacing: 3) {
                    Text(index < labels.count ? labels[index] : "Output \(index)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    HStack(spacing: 8) {
                        GeometryReader { geometry in
                            ZStack(alignment: .leading) {
                                RoundedRectangle(cornerRadius: 4)
                                    .fill(Color.secondary.opacity(0.15))
                                RoundedRectangle(cornerRadius: 4)
                                    .fill(Color.red)
                                    .frame(width: geometry.size.width * CGFloat(max(value, 0) / maxValue))
                            }
                        }
                        .frame(height: 14)
                        Text("\(Int(value.rounded()))")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(minWidth: 28, alignment: .trailing)
                    }
                }
            }
        }
        .padding(.vertical, 4)
    }
}

#Preview {
    ContentView()
}
