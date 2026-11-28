//
//  CoreMLServices.swift
//  ValorantMatchForecaster
//
//  Created by Amadeus on 16/09/26.
//

import Foundation
import CoreML

class CoreMLServices {

    let model = try? valorant_match_forecastor(configuration: .init())

    // Display name -> sanitized model feature suffix (the .mlmodel's original one-hot
    // category names contained spaces/periods/accents that crash Core ML's Swift codegen,
    // so the model file's feature names were sanitized to valid Swift identifiers).
    private static let teams: [(display: String, key: String)] = [
        ("100 Thieves", "100_Thieves"), ("All Gamers", "All_Gamers"), ("Attacking Soul Esports", "Attacking_Soul_Esports"),
        ("BBL Esports", "BBL_Esports"), ("BLEED", "BLEED"), ("Bilibili Gaming", "Bilibili_Gaming"),
        ("Cloud9", "Cloud9"), ("DRX", "DRX"), ("DetonatioN FocusMe", "DetonatioN_FocusMe"),
        ("Douyu Gaming", "Douyu_Gaming"), ("Dragon Ranger Gaming", "Dragon_Ranger_Gaming"), ("EDward Gaming", "EDward_Gaming"),
        ("Evil Geniuses", "Evil_Geniuses"), ("FNATIC", "FNATIC"), ("FURIA", "FURIA"),
        ("FUT Esports", "FUT_Esports"), ("Four Angry Men", "Four_Angry_Men"), ("FunPlus Phoenix", "FunPlus_Phoenix"),
        ("G2 Esports", "G2_Esports"), ("GIANTX", "GIANTX"), ("Gank Gaming", "Gank_Gaming"),
        ("Gen.G", "Gen_G"), ("Gentle Mates", "Gentle_Mates"), ("Giants Gaming", "Giants_Gaming"),
        ("Global Esports", "Global_Esports"), ("Invincible Gaming", "Invincible_Gaming"), ("JDG Esports", "JDG_Esports"),
        ("KOI", "KOI"), ("KRÜ Esports", "KRU_Esports"), ("Karmine Corp", "Karmine_Corp"),
        ("Kingzone", "Kingzone"), ("LEVIATÁN", "LEVIATAN"), ("LOUD", "LOUD"),
        ("MIBR", "MIBR"), ("Monarch Effect", "Monarch_Effect"), ("NRG Esports", "NRG_Esports"),
        ("Natus Vincere", "Natus_Vincere"), ("Night Wings Gaming", "Night_Wings_Gaming"), ("Nova Esports", "Nova_Esports"),
        ("Number One Player", "Number_One_Player"), ("Paper Rex", "Paper_Rex"), ("Rare Atom", "Rare_Atom"),
        ("Rex Regum Qeon", "Rex_Regum_Qeon"), ("Royal Never Give Up", "Royal_Never_Give_Up"), ("Sentinels", "Sentinels"),
        ("Shenzhen NTER", "Shenzhen_NTER"), ("T1", "T1"), ("TYLOO", "TYLOO"),
        ("Talon Esports", "Talon_Esports"), ("Team Heretics", "Team_Heretics"), ("Team Liquid", "Team_Liquid"),
        ("Team Secret", "Team_Secret"), ("Team Vitality", "Team_Vitality"), ("Titan Esports Club", "Titan_Esports_Club"),
        ("Totoro Gaming", "Totoro_Gaming"), ("Trace Esports", "Trace_Esports"), ("Weibo Gaming", "Weibo_Gaming"),
        ("Wolves Esports", "Wolves_Esports"), ("ZETA DIVISION", "ZETA_DIVISION")
    ]

    private static let maps: [String] = [
        "Abyss", "Ascent", "Bind", "Breeze", "Fracture",
        "Haven", "Icebox", "Lotus", "Pearl", "Split", "Sunset"
    ]

    /// Human-readable team names, in a stable order, for building UI pickers.
    static var teamNames: [String] { teams.map(\.display) }

    /// Human-readable map names, in a stable order, for building UI pickers.
    static var mapNames: [String] { maps }

    /// Human-readable labels for the model's 9 `predicted_scores` outputs, in the order the
    /// model's "output_order" metadata defines them, using the actual matchup's team names.
    static func outputLabels(teamA: String, teamB: String) -> [String] {
        [
            "\(teamA) Score", "\(teamA) Attacker Score", "\(teamA) Defender Score", "\(teamA) Overtime Score",
            "\(teamB) Score", "\(teamB) Attacker Score", "\(teamB) Defender Score", "\(teamB) Overtime Score",
            "Match Duration"
        ]
    }

    enum PredictionError: Error {
        case modelUnavailable
        case unknownTeam(String)
        case unknownMap(String)
    }

    /// Builds the 131-feature one-hot input the model expects from human-readable match details.
    private func buildInput(teamA: String, teamB: String, map: String, year: Int, tournamentTier: Int) throws -> MLFeatureProvider {
        guard Self.teams.contains(where: { $0.display == teamA }) else { throw PredictionError.unknownTeam(teamA) }
        guard Self.teams.contains(where: { $0.display == teamB }) else { throw PredictionError.unknownTeam(teamB) }
        guard Self.maps.contains(map) else { throw PredictionError.unknownMap(map) }

        var features: [String: MLFeatureValue] = [
            "year": MLFeatureValue(double: Double(year)),
            "tournament_tier": MLFeatureValue(double: Double(tournamentTier))
        ]

        for team in Self.teams {
            features["team_a_\(team.key)"] = MLFeatureValue(double: team.display == teamA ? 1.0 : 0.0)
            features["team_b_\(team.key)"] = MLFeatureValue(double: team.display == teamB ? 1.0 : 0.0)
        }

        for candidateMap in Self.maps {
            features["map_\(candidateMap)"] = MLFeatureValue(double: candidateMap == map ? 1.0 : 0.0)
        }

        return try MLDictionaryFeatureProvider(dictionary: features)
    }

    /// Runs the CatBoost model for a matchup and returns the raw 9-value prediction array.
    func predict(teamA: String, teamB: String, map: String, year: Int, tournamentTier: Int) throws -> [Double] {
        guard let model else { throw PredictionError.modelUnavailable }

        let input = try buildInput(teamA: teamA, teamB: teamB, map: map, year: year, tournamentTier: tournamentTier)
        let output = try model.model.prediction(from: input)

        guard let multiArray = output.featureValue(for: "predicted_scores")?.multiArrayValue else {
            return []
        }

        return (0..<multiArray.count).map { multiArray[$0].doubleValue }
    }
}
