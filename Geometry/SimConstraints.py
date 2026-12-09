class SimConstraints:
    # --------------------------------------------------------------
    # Parameters of the BPMs
                 
    # Surface placement [m]
    bpm0CenterPrimary = -1515.0 * 1e-3
    bpm1CenterPrimary = 4944.0 * 1e-3
    bpm2CenterPrimary = 7168.0 * 1e-3
    bpm3CenterPrimary = 9393.0 * 1e-3
    
    bpm0CenterLong = 0.0
    bpm1CenterLong = 0.0
    bpm2CenterLong = -0.194 * 1e-3
    bpm3CenterLong = 0.142 * 1e-3
    
    bpm0CenterShort = 0.0
    bpm1CenterShort = 0.0
    bpm2CenterShort = 2.942 * 1e-3
    bpm3CenterShort = 3.246 * 1e-3

    # Survey resolution of the BPMs [m]
    bpm0ResolutionSurveyLong = 0.05 * 1e-3
    bpm1ResolutionSurveyLong = 0.05 * 1e-3
    bpm2ResolutionSurveyLong = 0.05 * 1e-3
    bpm3ResolutionSurveyLong = 0.05 * 1e-3

    bpm0ResolutionSurveyShort = 0.05 * 1e-3
    bpm1ResolutionSurveyShort = 0.05 * 1e-3
    bpm2ResolutionSurveyShort = 0.05 * 1e-3
    bpm3ResolutionSurveyShort = 0.05 * 1e-3

    # Estimated resolution of the BPMs [m]
    bpm0ResolutionEstLong = 60.81 * 1e-6
    bpm1ResolutionEstLong = 39.57 * 1e-6
    bpm2ResolutionEstLong = 34.17 * 1e-6
    bpm3ResolutionEstLong = 53.10 * 1e-6

    bpm0ResolutionEstShort = 60.81 * 1e-6
    bpm1ResolutionEstShort = 36.06 * 1e-6
    bpm2ResolutionEstShort = 40.12 * 1e-6
    bpm3ResolutionEstShort = 46.33 * 1e-6

    # --------------------------------------------------------------
    # Parameters of the quads
                 
    # Dimensions [m]
    quad1HalfPrimary = 486.664 * 1e-3
    quad2HalfPrimary = 486.664 * 1e-3
    quad3HalfPrimary = 486.664 * 1e-3

    quad1HalfLong = 2000 * 1e-3
    quad2HalfLong = 2000 * 1e-3
    quad3HalfLong = 2000 * 1e-3

    quad1HalfShort = 2000 * 1e-3
    quad2HalfShort = 2000 * 1e-3
    quad3HalfShort = 2000 * 1e-3
    
    # Placement [m]
    quad0CenterPrimary = -1900 * 1e-3
    quad1CenterPrimary = 4157 * 1e-3
    quad2CenterPrimary = 6382 * 1e-3
    quad3CenterPrimary = 8606 * 1e-3

    quad0CenterLong = 0.056 * 1e-3
    quad1CenterLong = -0.194 * 1e-3
    quad2CenterLong = -0.253 * 1e-3
    quad3CenterLong = -0.146 * 1e-3

    quad0CenterShort = 1.821 * 1e-3
    quad1CenterShort = 3.429 * 1e-3
    quad2CenterShort = 2.659 * 1e-3
    quad3CenterShort = 3.601 * 1e-3

    # Rotation [rad]
    quad1Pitch = 0
    quad2Pitch = 0
    quad3Pitch = 0

    quad1Yaw = 0
    quad2Yaw = 0
    quad3Yaw = 0

    # Survey precision of the quads, used as the widths of the 
    # survey constraints in the alignment fits
    quadSurveySigmaShift = 100 * 1e-6 # [m]
    quadSurveySigmaTilt = 1 * 1e-9 # [rad]

    # --------------------------------------------------------------
    # Reference

    # Al foil location [m]
    alFoilCenterPrimary = 0.0

    # Steering response J: change of the effective alignment parameters 
    # per unit change of the beam vector (x, x') at BPM0, rows in the 
    # getAlignmentPars order, columns (x, x') [m/m, m/rad; rad/m, rad/rad] 
    # (setSteeringResponse, 0 -> no correction; 
    # estimate with SteeringResponseEstimationRunCsv.py)
    steeringResponseLong = [
        [0.0, 0.0], # bpm0 shift
        [0.0, 0.0], # bpm1 shift
        [0.0, 0.0], # bpm2 shift
        [0.0, 0.0], # bpm3 shift
        [0.0, 0.0], # quad1 shift
        [0.0, 0.0], # quad2 shift
        [0.0, 0.0], # quad3 shift
        [0.0, 0.0], # quad1 tilt
        [0.0, 0.0], # quad2 tilt
        [0.0, 0.0], # quad3 tilt
    ]

    steeringResponseShort = [
        [0.0, 0.0], # bpm0 shift
        [0.0, 0.0], # bpm1 shift
        [0.0, 0.0], # bpm2 shift
        [0.0, 0.0], # bpm3 shift
        [0.0, 0.0], # quad1 shift
        [0.0, 0.0], # quad2 shift
        [0.0, 0.0], # quad3 shift
        [0.0, 0.0], # quad1 tilt
        [0.0, 0.0], # quad2 tilt
        [0.0, 0.0], # quad3 tilt
    ]

    # Gradient dependent systematic of the reference orbit: (x, x') covariance 
    # at the reference [m^2, m rad; m rad, rad^2] (setGradientSystematicCov, 
    # 0 -> no contribution; estimate with GradientSystematicEstimationRunCsv.py)
    gradientSystematicCovLong = [
        [0.0, 0.0],
        [0.0, 0.0],
    ]
    gradientSystematicCovShort = [
        [0.0, 0.0],
        [0.0, 0.0],
    ]

    # Beam bunch parameters at the reference: spot size [m], 
    # angular divergence [rad], size-divergence correlation coefficient
    # (setBeamBunchCov, 0 -> zero bunch covariance)
    referenceBeamSizeLong = 0.0
    referenceBeamDivergenceLong = 0.0
    referenceBeamCorrelationLong = 0.0

    referenceBeamSizeShort = 0.0
    referenceBeamDivergenceShort = 0.0
    referenceBeamCorrelationShort = 0.0

    # Alignment samples: the orbit covariance at the reference is 
    # diag(RMS^2) of the sample shifts about the current alignment 
    # for more than alignmentSampleRmsThreshold samples, 
    # diag(half-range^2) otherwise (setAlignmentSampleRmsThreshold)
    alignmentSampleRmsThreshold = 10
