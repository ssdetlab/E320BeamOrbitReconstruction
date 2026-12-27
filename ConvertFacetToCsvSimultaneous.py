import sys
import csv
import numpy as np
import numpy.typing as npt
from pathlib import Path
from collections import defaultdict

project_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(project_dir / "Io"))
sys.path.insert(0, str(project_dir / "Geometry"))
sys.path.insert(0, str(project_dir / "Beamline"))

from Io.FacetDataset import FacetDataset
from SplitSteeringSampleRun import splitSteeringConditions
from ConvertFacetToCsv import getScalarColumns, getChangingColumns, getNanFreeShots, getShotsInLimits, getNonZeroShots, getCleanShots

# --------------------------------------------------------------
# Simultaneous conversion of a reference sample (e.g. the no-steering
# scan) and a steering sample into CSV, with the beam cleaning of
# ConvertFacetToCsv and a common set of gradient settings.
#
# Per file, the shots go through the checks of ConvertFacetToCsv: NaN
# check, PV limits, change check of the PVs. The shots of a reference file
# form one steering, the shots of a steering file are split into steering
# conditions with the BPM0 grid procedure (splitSteeringConditions). Every
# steering (the reference and each steering condition) is cleaned as one
# condition of ConvertFacetToCsv: PMT zeros, deviations of the per-shot PVs.
# A reference sample of several files is one steering, cleaned per file.
#
# Then:
# - the shots of all the steerings are grouped into gradient settings (all
#   three gradients within gradientTolerance of the first shot of the setting);
# - per steering, the settings with at least minSettingShots shots are kept;
# - the steering conditions with less than minSettings kept settings are
#   excluded (the reference has to pass);
# - the settings kept in all the remaining steerings form the common set;
# - per steering, nShots is the largest number of shots common to all its
#   common settings (their smallest number of shots), and the first nShots
#   shots (in time order) of each common setting are written out.
# The alignment fits of the steerings then use the same gradient settings,
# with an equal number of shots per setting within each steering.
#
# Output: the steering CSV of the reference shots and the steering CSV of
# the steering shots (BPM x, BPM y, quad gradients, EPICS offsets of the
# BPM x, EPICS offsets of the BPM y [m]), and, per file, the CSV of all the
# changing PVs of the written shots (header: condition, common index, PV
# names; condition -1 for the reference).

# --------------------------------------------------------------
# EPICS BPM offsets (AOFF + OFF.B from the archive) [mm]

# No-steering sample (June 1 - Oct 7, 2026)
noSteeringBpm0OffsetX = -0.149
noSteeringBpm0OffsetY = 0.335

noSteeringBpm1OffsetX = -1.000 + 1.350
noSteeringBpm1OffsetY = -1.073

noSteeringBpm2OffsetX = -1.000
noSteeringBpm2OffsetY = 0.14

noSteeringBpm3OffsetX = 0.548
noSteeringBpm3OffsetY = 0.74

# Steering sample (Oct 15, 2026); the BPM2 x offset changes (_1 -> _2)
# in BEAMPHYS_18651, condition 4, gradient step 7
bpm0OffsetX = -0.149
bpm0OffsetY = 0.335

bpm1OffsetX = -1.000
bpm1OffsetY = -1.073

bpm2OffsetX_1 = -0.800
bpm2OffsetY_1 = 0.14
bpm2OffsetX_2 = -0.800 + 0.2
bpm2OffsetY_2 = 0.14

bpm3OffsetX = 1.338
bpm3OffsetY = -0.15

# --------------------------------------------------------------
def readFacetFile(
        filePath: str,
        minRelStdDev: float,
        pvLimits: dict[str, tuple[float, float]]) -> dict:
    """
    Shots of a FACET-II file after the NaN check, the PV limits and the
    change check of the PVs (as in ConvertFacetToCsv)

    filePath: path to the FACET-II file
    minRelStdDev: minimal relative standard deviation of a changing PV
    pvLimits: PV name -> (minimal value, maximal value) [PV units],
        -np.inf / np.inf for no limit

    return: common indices, PV names, PV values (one row per PV), per-shot PV
        flags, PMT flags, BPM x [m], BPM y [m], quad gradients [T/m] and
        steering corrector of the remaining shots
    """
    data = FacetDataset(filePath)

    scalars = data.data_struct.scalars
    indices = np.array(data.data_struct.scalars.common_index, dtype=np.int64)

    print("-"*50)
    print(filePath)

    bsa = scalars.value["BSA_List_S20"]
    magnets = scalars.value["nonBSA_List_S20Magnets"]

    steerXcor = np.array(magnets["LI20_XCOR_3116_BACT"][indices], dtype=np.float64)

    bpmXs = np.array([
        bsa["BPMS_LI20_3156_X"][indices],
        bsa["BPMS_LI20_3218_X"][indices],
        bsa["BPMS_LI20_3265_X"][indices],
        bsa["BPMS_LI20_3315_X"][indices]], dtype=np.float64).transpose() * 1e-3
    bpmYs = np.array([
        bsa["BPMS_LI20_3156_Y"][indices],
        bsa["BPMS_LI20_3218_Y"][indices],
        bsa["BPMS_LI20_3265_Y"][indices],
        bsa["BPMS_LI20_3315_Y"][indices]], dtype=np.float64).transpose() * 1e-3

    quadGrads = np.array([
        np.abs(magnets["LI20_LGPS_3141_BACT"][indices]),
        np.abs(magnets["LI20_LGPS_3261_BACT"][indices]),
        np.abs(magnets["LI20_LGPS_3091_BACT"][indices])], dtype=np.float64).transpose() * 1e-1

    keys, columns, perShot = getScalarColumns(scalars, indices)

    # ------------------------------------------------------
    # Shots with a NaN in any of the PVs read; the PVs of the steering
    # CSV are always checked, the other PVs unless they are NaN in many shots
    nanFree, allNan = getNanFreeShots(columns)
    for i in allNan:
        print(f"{keys[i]}: NaN in many shots, not checked for NaNs")
    steeringColumns = np.concatenate([bpmXs, bpmYs, quadGrads, steerXcor[:,None]], axis=1).transpose()
    nanFree &= ~np.any(np.isnan(steeringColumns), axis=0)
    print(f"{len(indices)} shots, {np.sum(~nanFree)} with a NaN thrown away")
    if (np.sum(nanFree) == 0):
        raise RuntimeError(f"{filePath}: no shots without a NaN")

    # ------------------------------------------------------
    # Shots with a PV outside its limits
    inLimits, nOut = getShotsInLimits(keys, columns[:,nanFree], pvLimits)
    for i, (key, (minValue, maxValue)) in enumerate(pvLimits.items()):
        print(f"{key}: [{minValue}, {maxValue}], {nOut[i]} shots outside")
    print(f"{np.sum(nanFree)} shots, {np.sum(~inLimits)} outside the PV limits thrown away")
    if (np.sum(inLimits) == 0):
        raise RuntimeError(f"{filePath}: no shots within the PV limits")
    selected = np.flatnonzero(nanFree)[inLimits]

    # ------------------------------------------------------
    # PVs changing over the file
    columns = columns[:,selected]
    changing = getChangingColumns(columns, minRelStdDev)
    keys = [keys[i] for i in changing]
    columns = columns[changing]
    perShot = perShot[changing]
    pmts = np.array([key.startswith("PMT_") for key in keys], dtype=np.bool_)
    print(f"{len(selected)} shots, {len(keys)} changing PVs, {np.sum(perShot)} per-shot PVs used for the cleaning, "
          f"{np.sum(pmts)} PMTs checked for zeros")

    return {
        "indices": indices[selected],
        "keys": keys,
        "columns": columns,
        "perShot": perShot,
        "pmts": pmts,
        "bpmXs": bpmXs[selected],
        "bpmYs": bpmYs[selected],
        "quadGrads": quadGrads[selected],
        "steerXcor": steerXcor[selected]}

# --------------------------------------------------------------
def cleanSteering(
        fileData: dict,
        shots: npt.NDArray[np.int64],
        qLow: float,
        qHigh: float,
        threshold: float) -> npt.NDArray[np.int64]:
    """
    Beam cleaning of the shots of one steering in one file (as one condition
    of ConvertFacetToCsv): shots with PMT zeros, then shots deviating in
    the per-shot PVs are thrown away

    fileData: file data from readFacetFile
    shots: shot indices of the steering in the file data
    qLow: lower quantile
    qHigh: upper quantile
    threshold: maximal deviation [standard deviations]

    return: kept shot indices
    """
    columns = fileData["columns"]
    nonZeroShots = shots[getNonZeroShots(columns[np.ix_(fileData["pmts"], shots)])]
    keep, nCut = getCleanShots(columns[np.ix_(fileData["perShot"], nonZeroShots)], qLow, qHigh, threshold)
    print(f"  {len(shots)} shots, BPM0 "
          f"({np.mean(fileData['bpmXs'][shots,0]) * 1e3:.3f}, {np.mean(fileData['bpmYs'][shots,0]) * 1e3:.3f}) mm, "
          f"{len(shots) - len(nonZeroShots)} thrown away for PMT zeros, "
          f"{len(nonZeroShots) - np.sum(keep)} for the deviations")
    cleaningKeys = [fileData["keys"][i] for i in np.flatnonzero(fileData["perShot"])]
    for i in np.argsort(-nCut):
        if (nCut[i] == 0):
            break
        print(f"    {cleaningKeys[i]}: {nCut[i]}")
    return nonZeroShots[keep]

# --------------------------------------------------------------
def getGradientSettings(
        quadGrads: npt.NDArray[np.float64],
        gradientTolerance: float) -> tuple[npt.NDArray[np.int64], list[npt.NDArray[np.float64]]]:
    """
    Gradient setting of each shot: a shot belongs to the first setting
    whose first shot has all three gradients within gradientTolerance,
    otherwise it starts a new setting

    quadGrads: quadrupole gradients [T/m]
    gradientTolerance: maximal gradient difference within a setting [T/m]

    return: setting label per shot, gradients of the first shot per setting [T/m]
    """
    labels = np.zeros(shape=(len(quadGrads)), dtype=np.int64)
    centres = []
    for idx in range(len(quadGrads)):
        for label, centre in enumerate(centres):
            if (np.max(np.abs(quadGrads[idx] - centre)) < gradientTolerance):
                labels[idx] = label
                break
        else:
            labels[idx] = len(centres)
            centres.append(quadGrads[idx])
    return labels, centres

# --------------------------------------------------------------
def getEqualShots(
        settingShots: dict[int, list[tuple[int, int]]],
        settings: list[int]) -> list[tuple[int, int]]:
    """
    First nShots shots (in time order) of each of the settings of a steering,
    nShots the smallest number of shots of these settings

    settingShots: setting label -> shots (file, shot index) of the steering, in time order
    settings: gradient settings to select

    return: selected shots (file, shot index)
    """
    nShots = min(len(settingShots[label]) for label in settings)
    return [shot for label in settings for shot in settingShots[label][:nShots]]

# --------------------------------------------------------------
def getBpmOffsets(
        filePath: str,
        isReference: bool,
        bpmXs: npt.NDArray[np.float64],
        quadGrads: npt.NDArray[np.float64],
        shots: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
    """
    EPICS offsets of the BPM readings per written shot: the no-steering
    offsets for the reference; for the steering sample, the BPM2 x offset
    changes at the first shot of condition 4 (BPM0 x between 0.2 and 0.5 mm)
    with the gradients of step 7 in BEAMPHYS_18651, all later shots of that
    file and the shots of the other files have the changed offset; step 7
    of condition 4 has to be among the written shots of BEAMPHYS_18651

    filePath: path to the FACET-II file
    isReference: the file belongs to the reference sample
    bpmXs: BPM x readings [m]
    quadGrads: quadrupole gradients [T/m]
    shots: written shot indices, in time order

    return: offsets of BPM0-BPM3 x, BPM0-BPM3 y per shot [m]
    """
    offsets = np.zeros(shape=(len(shots), 8), dtype=np.float64)
    if (isReference):
        offsets[:,:] = np.array([
            noSteeringBpm0OffsetX,
            noSteeringBpm1OffsetX,
            noSteeringBpm2OffsetX,
            noSteeringBpm3OffsetX,
            noSteeringBpm0OffsetY,
            noSteeringBpm1OffsetY,
            noSteeringBpm2OffsetY,
            noSteeringBpm3OffsetY]) * 1e-3
        return offsets

    isFirstFile = filePath.find("18651") != -1
    hitStep7 = False
    hitCondition4 = False
    for i, shot in enumerate(shots):
        if (bpmXs[shot, 0] > 0.2e-3 and bpmXs[shot, 0] < 0.5e-3):
            hitCondition4 = True
        isQuadGrad1 = np.abs(quadGrads[shot, 0] - 12) < 0.1
        isQuadGrad2 = np.abs(quadGrads[shot, 1] - 17.137) < 0.1
        isQuadGrad3 = np.abs(quadGrads[shot, 2] - 10.287) < 0.1
        if (hitCondition4 and isQuadGrad1 and isQuadGrad2 and isQuadGrad3):
            hitStep7 = True

        if (isFirstFile and not hitStep7):
            offsets[i,:] = np.array([
                bpm0OffsetX,
                bpm1OffsetX,
                bpm2OffsetX_1,
                bpm3OffsetX,
                bpm0OffsetY,
                bpm1OffsetY,
                bpm2OffsetY_1,
                bpm3OffsetY]) * 1e-3
        else:
            offsets[i,:] = np.array([
                bpm0OffsetX,
                bpm1OffsetX,
                bpm2OffsetX_2,
                bpm3OffsetX,
                bpm0OffsetY,
                bpm1OffsetY,
                bpm2OffsetY_2,
                bpm3OffsetY]) * 1e-3
    if (isFirstFile and not hitStep7):
        raise RuntimeError(f"{filePath}: no written shot of condition 4, step 7, the BPM2 x offset change is not placed")
    return offsets

# --------------------------------------------------------------
def processRun(
        pathsToReferenceFiles: list[str],
        pathsToSteeringFiles: list[str],
        pathToOutReferenceFile: str,
        pathToOutSteeringFile: str,
        pathToOutDirAllPvs: str,
        minRelStdDev: float,
        qLow: float,
        qHigh: float,
        threshold: float,
        pvLimits: dict[str, tuple[float, float]],
        gradientTolerance: float,
        minSettingShots: int,
        minSettings: int) -> None:
    filePaths = pathsToReferenceFiles + pathsToSteeringFiles
    fileData = [readFacetFile(filePath, minRelStdDev, pvLimits) for filePath in filePaths]

    # ------------------------------------------------------
    # Steerings: the reference (one steering over its files) and the
    # steering conditions of the steering files; shots as (file, shot index)
    print("="*50)
    print("Beam cleaning per steering")
    reference = []
    for f in range(len(pathsToReferenceFiles)):
        print(f"{filePaths[f]}: reference")
        shots = cleanSteering(fileData[f], np.arange(len(fileData[f]["indices"])), qLow, qHigh, threshold)
        reference += [(f, shot) for shot in shots]
    steerings = [reference]
    steeringNames = ["reference"]
    steeringConditions = [-1]
    for f in range(len(pathsToReferenceFiles), len(filePaths)):
        conditions = splitSteeringConditions(fileData[f]["bpmXs"][:,0], fileData[f]["bpmYs"][:,0])
        print(f"{filePaths[f]}: {len(conditions)} steering conditions, "
              f"{len(fileData[f]['indices']) - sum([len(shots) for shots in conditions])} shots outside the conditions dropped")
        for c, shots in enumerate(conditions):
            print(f"  condition {c}:")
            shots = cleanSteering(fileData[f], shots, qLow, qHigh, threshold)
            steerings.append([(f, shot) for shot in shots])
            steeringNames.append(f"{Path(filePaths[f]).stem} condition {c}")
            steeringConditions.append(c)

    # ------------------------------------------------------
    # Gradient settings of the shots of all the steerings
    allShots = [shot for steering in steerings for shot in steering]
    labels, centres = getGradientSettings(
            np.array([fileData[f]["quadGrads"][shot] for f, shot in allShots]), gradientTolerance)
    shotLabels = {shot: labels[i] for i, shot in enumerate(allShots)}

    # Settings with at least minSettingShots shots per steering
    print("="*50)
    print(f"{len(centres)} gradient settings, settings with at least {minSettingShots} shots per steering")
    settingShots = []
    keptSettings = []
    for s, steering in enumerate(steerings):
        shotsPerSetting = defaultdict(list)
        for shot in steering:
            shotsPerSetting[shotLabels[shot]].append(shot)
        settingShots.append(shotsPerSetting)
        keptSettings.append(set(label for label, shots in shotsPerSetting.items() if len(shots) >= minSettingShots))
        print(f"  {steeringNames[s]}: {len(steering)} shots, {len(shotsPerSetting)} settings, "
              f"{len(keptSettings[s])} with at least {minSettingShots} shots")

    # Steering conditions with at least minSettings settings
    if (len(keptSettings[0]) < minSettings):
        raise RuntimeError(f"Reference: {len(keptSettings[0])} settings with at least {minSettingShots} shots, "
                           f"less than {minSettings}")
    remaining = [s for s in range(len(steerings)) if len(keptSettings[s]) >= minSettings]
    for s in range(len(steerings)):
        if (s not in remaining):
            print(f"  {steeringNames[s]}: less than {minSettings} settings, excluded")

    # Common settings of the remaining steerings
    commonSettings = set(keptSettings[0])
    for s in remaining:
        commonSettings &= keptSettings[s]
    commonSettings = sorted(commonSettings)
    if (len(commonSettings) == 0):
        raise RuntimeError("No common gradient setting")
    print(f"{len(commonSettings)} common gradient settings:")
    for label in commonSettings:
        print(f"  ({centres[label][0]:.3f}, {centres[label][1]:.3f}, {centres[label][2]:.3f}) T/m")

    # Equal number of shots per common setting within each steering
    selectedShots = defaultdict(list)
    selectedConditions = defaultdict(list)
    for s in remaining:
        shots = getEqualShots(settingShots[s], commonSettings)
        print(f"  {steeringNames[s]}: {len(shots) // len(commonSettings)} shots per setting, {len(shots)} shots")
        for f, shot in shots:
            selectedShots[f].append(shot)
            selectedConditions[f].append(steeringConditions[s])

    # ------------------------------------------------------
    # Steering CSVs: reference, steering
    outFiles = {
        "reference": open(pathToOutReferenceFile, "w", newline=""),
        "steering": open(pathToOutSteeringFile, "w", newline="")}
    writers = {name: csv.writer(outFile, delimiter=",", quotechar="|", quoting=csv.QUOTE_MINIMAL)
               for name, outFile in outFiles.items()}

    for f, filePath in enumerate(filePaths):
        data = fileData[f]
        order = np.argsort(selectedShots[f])
        keptShots = np.array(selectedShots[f], dtype=np.int64)[order]
        keptConditions = np.array(selectedConditions[f], dtype=np.int64)[order]
        isReference = f < len(pathsToReferenceFiles)
        writer = writers["reference"] if isReference else writers["steering"]

        bpmXs = data["bpmXs"]
        bpmYs = data["bpmYs"]
        quadGrads = data["quadGrads"]
        bpmOffsets = getBpmOffsets(filePath, isReference, bpmXs, quadGrads, keptShots)
        for i, shot in enumerate(keptShots):
            writer.writerow([
                bpmXs[shot, 0],
                bpmXs[shot, 1],
                bpmXs[shot, 2],
                bpmXs[shot, 3],
                bpmYs[shot, 0],
                bpmYs[shot, 1],
                bpmYs[shot, 2],
                bpmYs[shot, 3],
                quadGrads[shot, 0],
                quadGrads[shot, 1],
                quadGrads[shot, 2]] + list(bpmOffsets[i]))

        # ------------------------------------------------------
        # All changing PVs of the file
        pathToOutFileAllPvs = str(Path(pathToOutDirAllPvs) / (Path(filePath).stem + "-all-pvs.csv"))
        outFileAllPvs = open(pathToOutFileAllPvs, "w", newline="")
        writerAllPvs = csv.writer(outFileAllPvs, delimiter=",", quotechar="|", quoting=csv.QUOTE_MINIMAL)
        writerAllPvs.writerow(["condition", "common_index"] + data["keys"])
        for c, shot in zip(keptConditions, keptShots):
            writerAllPvs.writerow([c, data["indices"][shot]] + list(data["columns"][:,shot]))
        outFileAllPvs.close()

        print(f"{filePath}: {len(keptShots)} shots written")
        print(f"Output: {pathToOutFileAllPvs}")

    for outFile in outFiles.values():
        outFile.close()
    print("-"*50)
    print(f"Output: {pathToOutReferenceFile}, {pathToOutSteeringFile}")

if __name__ == "__main__":
    # ------------------------------------------------------
    # FACET-II files
    pathsToReferenceFiles = [
            "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/raw/BEAMPHYS_18565/BEAMPHYS_18565.mat",
            ]
    pathsToSteeringFiles = [
            "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/raw/BEAMPHYS_18651/BEAMPHYS_18651.mat",
            "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/raw/BEAMPHYS_18652/BEAMPHYS_18652.mat",
            ]

    processRun(pathsToReferenceFiles = pathsToReferenceFiles,
               pathsToSteeringFiles = pathsToSteeringFiles,
               pathToOutReferenceFile = "outFileReference.csv",
               pathToOutSteeringFile = "outFileSteering.csv",
               pathToOutDirAllPvs = ".",
               minRelStdDev = 1e-9,
               qLow = 0.05,
               qHigh = 0.95,
               threshold = 5,
               pvLimits = {"BPMS_LI20_3156_TMIT": (1e9, np.inf)},
               gradientTolerance = 1e-2,
               minSettingShots = 35,
               minSettings = 10)
