class FacetConstraints:
    # Quads dimensions
    quad1HalfPrimary = 486.664 * 1e-3
    quad2HalfPrimary = 486.664 * 1e-3
    quad3HalfPrimary = 486.664 * 1e-3

    quad1HalfLong = 2000 * 1e-3
    quad2HalfLong = 2000 * 1e-3
    quad3HalfLong = 2000 * 1e-3

    quad1HalfShort = 2000 * 1e-3
    quad2HalfShort = 2000 * 1e-3
    quad3HalfShort = 2000 * 1e-3

    # --------------------------------------------------------------
    # Doug's survey parameters
    
    # Parameters of the BPMs
    bpm0CenterPrimary = 1991.310
    bpm1CenterPrimary = 1997.769
    bpm2CenterPrimary = 1999.993
    bpm3CenterPrimary = 2002.218
    
    bpm0CenterLong = 0.0
    bpm1CenterLong = 0.0
    bpm2CenterLong = 0.0
    bpm3CenterLong = 0.0
    
    bpm0CenterShort = 0.0
    bpm1CenterShort = 0.0
    bpm2CenterShort = 0.0
    bpm3CenterShort = 0.0

    # Survey resolution of the BPMs [m]
    bpm0ResolutionSurveyLong = 0.05 * 1e-3
    bpm1ResolutionSurveyLong = 0.05 * 1e-3
    bpm2ResolutionSurveyLong = 0.15 * 1e-3
    bpm3ResolutionSurveyLong = 0.15 * 1e-3

    bpm0ResolutionSurveyShort = 0.05 * 1e-3
    bpm1ResolutionSurveyShort = 0.05 * 1e-3
    bpm2ResolutionSurveyShort = 0.15 * 1e-3
    bpm3ResolutionSurveyShort = 0.15 * 1e-3

    # # Estimated resolution of the BPMs [m]
    # # SM scan, no steering
    # bpm0ResolutionEstLong = 5.13 * 1e-6
    # bpm1ResolutionEstLong = 6.06 * 1e-6
    # bpm2ResolutionEstLong = 14.25 * 1e-6
    # bpm3ResolutionEstLong = 13.75 * 1e-6

    # bpm0ResolutionEstShort = 5.13 * 1e-6
    # bpm1ResolutionEstShort = 7.54 * 1e-6
    # bpm2ResolutionEstShort = 14.36 * 1e-6
    # bpm3ResolutionEstShort = 13.70 * 1e-6

    # Estimated resolution of the BPMs [m]
    # SM scan, steering, average over steerings
    bpm0ResolutionEstLong = 4.27 * 1e-6
    bpm1ResolutionEstLong = 6.15 * 1e-6
    bpm2ResolutionEstLong = 10.39 * 1e-6
    bpm3ResolutionEstLong = 7.81 * 1e-6

    bpm0ResolutionEstShort = 11.48 * 1e-6
    bpm1ResolutionEstShort = 6.37 * 1e-6
    bpm2ResolutionEstShort = 10.49 * 1e-6
    bpm3ResolutionEstShort = 7.59 * 1e-6

    # EPICS offsets (BBA and orbit offsets) added to the raw BPM readings
    # in the production runs [m]; there are no offset PVs in the EPICS
    # frames, the CSV runs read the offsets per shot
    bpm0OffsetLong = 0.335 * 1e-3
    bpm1OffsetLong = -1.073 * 1e-3
    bpm2OffsetLong = 0.14 * 1e-3
    bpm3OffsetLong = 0.74 * 1e-3

    bpm0OffsetShort = -0.149 * 1e-3
    bpm1OffsetShort = (-1.000 + 1.350) * 1e-3
    bpm2OffsetShort = -1.000 * 1e-3
    bpm3OffsetShort = 0.548 * 1e-3

    # Parameters of the quads
    quad0CenterPrimary = 1990.925
    quad1CenterPrimary = 1996.982
    quad2CenterPrimary = 1999.207
    quad3CenterPrimary = 2001.431
	
    quad0CenterLong = 0.0
    quad1CenterLong = -0.194 * 1e-3
    quad2CenterLong = -0.253 * 1e-3
    quad3CenterLong = -0.146 * 1e-3

    quad0CenterShort = 0.0
    quad1CenterShort = 3.429 * 1e-3
    quad2CenterShort = 2.633 * 1e-3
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
    quadSurveySigmaShift = 0.1 * 1e-3 # [m]
    quadSurveySigmaTilt = 1 * 1e-3 # [rad]

    # PICENT location
    piccentCenterPrimary = 1992.825

    # Al foil location
    alFoilCenterPrimary = 1992.325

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
        [2.633088e-11, -1.269144e-11],
        [-1.269144e-11, 1.290686e-11],
    ]
    gradientSystematicCovShort = [
        [4.022629e-11, -2.848437e-11],
        [-2.848437e-11, 2.278256e-11],
    ]

    # Beam bunch parameters at the reference: spot size [m], 
    # angular divergence [rad], size-divergence correlation coefficient
    # (setBeamBunchCov, 0 -> zero bunch covariance)
    referenceBeamSizeLong = 0.03 * 1e-3
    referenceBeamDivergenceLong = 1.0 * 1e-6
    referenceBeamCorrelationLong = 0.0

    referenceBeamSizeShort = 0.03 * 1e-3
    referenceBeamDivergenceShort = 1.0 * 1e-6
    referenceBeamCorrelationShort = 0.0

    # Alignment samples: the orbit covariance at the reference is 
    # diag(RMS^2) of the sample shifts about the current alignment 
    # for more than alignmentSampleRmsThreshold samples, 
    # diag(half-range^2) otherwise (setAlignmentSampleRmsThreshold)
    alignmentSampleRmsThreshold = 100
