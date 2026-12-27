import sys
import csv
import numpy as np
import numpy.typing as npt
from pathlib import Path

project_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(project_dir / "Io"))
sys.path.insert(0, str(project_dir / "Geometry"))
sys.path.insert(0, str(project_dir / "Beamline"))

from Io.FacetDataset import FacetDataset
from SplitSteeringSampleRun import splitSteeringConditions

# --------------------------------------------------------------
# Conversion of the FACET-II scalars into CSV with beam cleaning.
#
# Per file, the PVs of the BSA_List_S20, nonBSA_List_S20 and
# nonBSA_List_S20Magnets lists are taken at the common shots, and the PVs
# that do not change over the file are dropped. The shots are split into
# steering conditions with the BPM0 grid procedure (splitSteeringConditions),
# shots outside the conditions are dropped. Before the split, the shots with
# a NaN in any of the PVs read are thrown away (PVs that are NaN in all the
# shots of the file are not checked), and so are the shots with a value
# of a PV outside its manual limits (pvLimits, e.g. a minimal TMIT to drop
# the shots without beam). Per condition, the shots with
# a zero reading of a PMT (PMT_ PVs, DAQ dropouts) are thrown away. Then,
# per changing per-shot PV v (BSA_List_S20), with the mean m_v and the
# standard deviation s_v of the remaining shots between the qLow and qHigh
# quantiles of v in the condition, a shot is thrown away if for any of them
#     |m_v - v| / s_v > threshold.
# PVs with s_v = 0 in a condition are not used in that condition. The slow
# (nonBSA) PVs are not used for the cleaning.
#
# Output: the steering CSV of the kept shots (BPM x, BPM y, quad gradients,
# steering corrector, all files in one CSV, as read by the alignment scripts)
# and, per file, the CSV of all the changing PVs of the kept shots
# (header: condition, common index, PV names).

# --------------------------------------------------------------
def getScalarColumns(
        scalars,
        indices: npt.NDArray[np.int64]) -> tuple[list[str], npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """
    PVs of the BSA_List_S20, nonBSA_List_S20 and nonBSA_List_S20Magnets lists
    at the common shots, PVs not covering all the common indices are dropped

    scalars: scalars of the FACET dataset
    indices: common shot indices (0-based)

    return: PV names, values (one row per PV, one column per shot),
        per-shot PV flags (BSA_List_S20)
    """
    keys = []
    columns = []
    perShot = []
    for listName in ["BSA_List_S20", "nonBSA_List_S20", "nonBSA_List_S20Magnets"]:
        for key,val in scalars.value[listName].items():
            if (len(val) <= np.max(indices)):
                print(f"{listName}/{key}: {len(val)} values for the max common index {np.max(indices)}, dropped")
                continue
            keys.append(key)
            columns.append(np.array(val[indices], dtype=np.float64))
            perShot.append(listName == "BSA_List_S20")
    return keys, np.array(columns, dtype=np.float64), np.array(perShot, dtype=np.bool_)

# --------------------------------------------------------------
def getChangingColumns(
        columns: npt.NDArray[np.float64],
        minRelStdDev: float) -> npt.NDArray[np.int64]:
    """
    PVs changing over the shots: finite mean and standard deviation,
    standard deviation relative to the absolute mean above minRelStdDev

    columns: values (one row per PV, one column per shot)
    minRelStdDev: minimal relative standard deviation

    return: indices of the changing PVs
    """
    changing = []
    for i in range(columns.shape[0]):
        mean = np.mean(columns[i])
        stdDev = np.std(columns[i])
        if (np.isfinite(mean) and np.isfinite(stdDev) and stdDev > minRelStdDev * np.abs(mean)):
            changing.append(i)
    return np.array(changing, dtype=np.int64)

# --------------------------------------------------------------
def getNanFreeShots(columns: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    """
    Shots without a NaN value in any of the PVs, PVs that are NaN in all
    the shots are not checked

    columns: values (one row per PV, one column per shot)

    return: mask of the shots without a NaN value, indices of the PVs
        that are NaN in all the shots
    """
    nans = np.isnan(columns)
    manyNan = np.sum(nans, axis=1) > nans.shape[1] * 0.1
    return ~np.any(nans[~manyNan], axis=0), np.flatnonzero(manyNan)

# --------------------------------------------------------------
def getShotsInLimits(
        keys: list[str],
        columns: npt.NDArray[np.float64],
        pvLimits: dict[str, tuple[float, float]]) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    """
    Shots with the values of the PVs within their limits,
    minimal value <= value <= maximal value; NaN values are outside the limits

    keys: PV names
    columns: values (one row per PV, one column per shot)
    pvLimits: PV name -> (minimal value, maximal value) [PV units],
        -np.inf / np.inf for no limit

    return: mask of the shots within the limits, number of shots outside the limits per PV in pvLimits
    """
    inLimits = np.ones(shape=(columns.shape[1]), dtype=np.bool_)
    nOut = np.zeros(shape=(len(pvLimits)), dtype=np.int64)
    for i, (key, (minValue, maxValue)) in enumerate(pvLimits.items()):
        if (key not in keys):
            raise KeyError(f"{key}: PV with limits not among the PVs read")
        values = columns[keys.index(key)]
        out = ~((values >= minValue) & (values <= maxValue))
        nOut[i] = np.sum(out)
        inLimits &= ~out
    return inLimits, nOut

# --------------------------------------------------------------
def getNonZeroShots(columns: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
    """
    Shots without a zero value in any of the PVs (e.g. PMT DAQ dropouts)

    columns: values (one row per PV, one column per shot)

    return: mask of the shots without a zero value
    """
    return np.all(columns != 0, axis=0)

# --------------------------------------------------------------
def getCleanShots(
        columns: npt.NDArray[np.float64],
        qLow: float,
        qHigh: float,
        threshold: float) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    """
    Beam cleaning of the shots of one steering condition: per PV, the mean
    and the standard deviation of the shots between the qLow and qHigh
    quantiles; a shot is thrown away if its deviation from the mean is above
    threshold standard deviations for any PV. PVs with zero standard deviation
    are not used, NaN values do not throw a shot away

    columns: values (one row per PV, one column per shot)
    qLow: lower quantile
    qHigh: upper quantile
    threshold: maximal deviation [standard deviations]

    return: mask of the kept shots, number of shots thrown away per PV
    """
    keep = np.ones(shape=(columns.shape[1]), dtype=np.bool_)
    nCut = np.zeros(shape=(columns.shape[0]), dtype=np.int64)
    for i in range(columns.shape[0]):
        low, high = np.nanquantile(columns[i], [qLow, qHigh])
        inRange = (columns[i] >= low) & (columns[i] <= high)
        mean = np.mean(columns[i][inRange])
        stdDev = np.std(columns[i][inRange])
        if (not np.isfinite(stdDev) or stdDev == 0):
            continue
        cut = np.abs(mean - columns[i]) / stdDev > threshold
        nCut[i] = np.sum(cut)
        keep &= ~cut
    return keep, nCut

# --------------------------------------------------------------
# EPICS BPM offsets

# # No-steering sample
# bpm0OffsetX = -0.149
# bpm0OffsetY = 0.335
# 
# bpm1OffsetX = -1.000 + 1.350
# bpm1OffsetY = -1.073
# 
# bpm2OffsetX = -1.000
# bpm2OffsetY = 0.14
# 
# bpm3OffsetX = 0.548
# bpm3OffsetY = 0.74

# Steering sample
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
def processRun(
        pathsToInFiles: list[str],
        pathToOutFile: str,
        pathToOutDirAllPvs: str,
        minRelStdDev: float,
        qLow: float,
        qHigh: float,
        threshold: float,
        pvLimits: dict[str, tuple[float, float]]) -> None:
    # ------------------------------------------------------
    # Steering CSV, all files
    outFile = open(pathToOutFile, "w", newline="")
    writer = csv.writer(outFile, delimiter=",", quotechar="|", quoting=csv.QUOTE_MINIMAL)

    for filePath in pathsToInFiles:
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
        # CSV are always checked, the other PVs unless they are NaN in all the shots
        nanFree, allNan = getNanFreeShots(columns)
        for i in allNan:
            print(f"{keys[i]}: NaN in all the shots, not checked for NaNs")
        steeringColumns = np.concatenate([bpmXs, bpmYs, quadGrads, steerXcor[:,None]], axis=1).transpose()
        nanFree &= ~np.any(np.isnan(steeringColumns), axis=0)
        print(f"{len(indices)} shots, {np.sum(~nanFree)} with a NaN thrown away")
        if (np.sum(nanFree) == 0):
            raise RuntimeError(f"{filePath}: no shots without a NaN")
        indices = indices[nanFree]
        columns = columns[:,nanFree]
        bpmXs = bpmXs[nanFree]
        bpmYs = bpmYs[nanFree]
        quadGrads = quadGrads[nanFree]
        steerXcor = steerXcor[nanFree]

        # ------------------------------------------------------
        # Shots with a PV outside its limits
        inLimits, nOut = getShotsInLimits(keys, columns, pvLimits)
        for i, (key, (minValue, maxValue)) in enumerate(pvLimits.items()):
            print(f"{key}: [{minValue}, {maxValue}], {nOut[i]} shots outside")
        print(f"{len(indices)} shots, {np.sum(~inLimits)} outside the PV limits thrown away")
        if (np.sum(inLimits) == 0):
            raise RuntimeError(f"{filePath}: no shots within the PV limits")
        indices = indices[inLimits]
        columns = columns[:,inLimits]
        bpmXs = bpmXs[inLimits]
        bpmYs = bpmYs[inLimits]
        quadGrads = quadGrads[inLimits]
        steerXcor = steerXcor[inLimits]

        # ------------------------------------------------------
        # PVs changing over the file
        changing = getChangingColumns(columns, minRelStdDev)
        keys = [keys[i] for i in changing]
        columns = columns[changing]
        perShot = perShot[changing]
        pmts = np.array([key.startswith("PMT_") for key in keys], dtype=np.bool_)
        cleaningKeys = [keys[i] for i in np.flatnonzero(perShot)]
        print(f"{len(indices)} shots, {len(keys)} changing PVs, {len(cleaningKeys)} per-shot PVs used for the cleaning, "
              f"{np.sum(pmts)} PMTs checked for zeros")

        # ------------------------------------------------------
        # Beam cleaning per steering condition
        conditions = splitSteeringConditions(bpmXs[:,0], bpmYs[:,0])
        print(f"{len(conditions)} steering conditions, "
              f"{len(indices) - sum([len(shots) for shots in conditions])} shots outside the conditions dropped")

        keptShots = []
        keptConditions = []
        for c, shots in enumerate(conditions):
            nonZeroShots = shots[getNonZeroShots(columns[np.ix_(pmts, shots)])]
            keep, nCut = getCleanShots(columns[np.ix_(perShot, nonZeroShots)], qLow, qHigh, threshold)
            keptShots.append(nonZeroShots[keep])
            keptConditions.append(np.full(shape=(np.sum(keep)), fill_value=c, dtype=np.int64))
            print(f"  condition {c}: {len(shots)} shots, BPM0 "
                  f"({np.mean(bpmXs[shots,0]) * 1e3:.3f}, {np.mean(bpmYs[shots,0]) * 1e3:.3f}) mm, "
                  f"{len(shots) - len(nonZeroShots)} thrown away for PMT zeros, "
                  f"{len(nonZeroShots) - np.sum(keep)} for the deviations")
            for i in np.argsort(-nCut):
                if (nCut[i] == 0):
                    break
                print(f"    {cleaningKeys[i]}: {nCut[i]}")
        keptShots = np.concatenate(keptShots)
        keptConditions = np.concatenate(keptConditions)

        # ------------------------------------------------------
        isFirstFile = filePath.find("18651") != -1
        hitStep7 = False
        hitCondition4 = False
        for shot in keptShots:
            if (bpmXs[shot, 0] > 0.2e-3 and bpmXs[shot, 0] < 0.5e-3):
                hitCondition4 = True
            isQuadGrad1 = np.abs(quadGrads[shot, 0] - 12) < 0.1
            isQuadGrad2 = np.abs(quadGrads[shot, 1] - 17.137) < 0.1
            isQuadGrad3 = np.abs(quadGrads[shot, 2] - 10.287) < 0.1
            if (hitCondition4 and isQuadGrad1 and isQuadGrad2 and isQuadGrad3):
                hitStep7 = True

            if (isFirstFile and not hitStep7):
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
                    quadGrads[shot, 2],
                    bpm0OffsetX * 1e-3,
                    bpm1OffsetX * 1e-3,
                    bpm2OffsetX_1 * 1e-3,
                    bpm3OffsetX * 1e-3,
                    bpm0OffsetY * 1e-3,
                    bpm1OffsetY * 1e-3,
                    bpm2OffsetY_1 * 1e-3,
                    bpm3OffsetY * 1e-3])
            else: 
                # print(f"HIT THE BPM OFFSET AT SHOT {shot}")
                # print(f"IS COND 4 {hitCondition4}")
                # print(f"IS STEP 7 {hitStep7}")
                # print(f"IS FIRST FILE {isFirstFile}")
                # input()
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
                    quadGrads[shot, 2],
                    bpm0OffsetX * 1e-3,
                    bpm1OffsetX * 1e-3,
                    bpm2OffsetX_2 * 1e-3,
                    bpm3OffsetX * 1e-3,
                    bpm0OffsetY * 1e-3,
                    bpm1OffsetY * 1e-3,
                    bpm2OffsetY_2 * 1e-3,
                    bpm3OffsetY * 1e-3])

        # ------------------------------------------------------
        # All changing PVs of the file
        pathToOutFileAllPvs = str(Path(pathToOutDirAllPvs) / (Path(filePath).stem + "-all-pvs.csv"))
        outFileAllPvs = open(pathToOutFileAllPvs, "w", newline="")
        writerAllPvs = csv.writer(outFileAllPvs, delimiter=",", quotechar="|", quoting=csv.QUOTE_MINIMAL)
        writerAllPvs.writerow(["condition", "common_index"] + keys)
        for c, shot in zip(keptConditions, keptShots):
            writerAllPvs.writerow([c, indices[shot]] + list(columns[:,shot]))
        outFileAllPvs.close()

        print(f"{len(keptShots)} shots kept")
        print(f"Output: {pathToOutFileAllPvs}")

    outFile.close()
    print("-"*50)
    print(f"Output: {pathToOutFile}")

if __name__ == "__main__":
    # ------------------------------------------------------
    # FACET-II files
    pathsToInFiles = [
            # "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/BEAMPHYS_14066/BEAMPHYS_14066.mat",
            # "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/BEAMPHYS_14067/BEAMPHYS_14067.mat",
            # "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/BEAMPHYS_14068/BEAMPHYS_14068.mat",
            # "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/BEAMPHYS_18565/BEAMPHYS_18565.mat",
            "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/BEAMPHYS_18651/BEAMPHYS_18651.mat",
            "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/BEAMPHYS_18652/BEAMPHYS_18652.mat",
            # "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/E320_17564/E320_17564.mat",
            # "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/E320_17659/E320_17659.mat",
            # "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/E320_17774/E320_17774.mat",
            # "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/E320_17962/E320_17962.mat",
            # "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/E320_17967/E320_17967.mat",
            # "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/quad_scan_data_facet/E320_17995/E320_17995.mat",
            ]

    processRun(pathsToInFiles = pathsToInFiles,
               pathToOutFile = "outFile.csv",
               pathToOutDirAllPvs = ".",
               minRelStdDev = 1e-9,
               qLow = 0.05,
               qHigh = 0.95,
               threshold = 5,
               pvLimits = {"TORO_LI20_1988_TMIT": (1e9, np.inf)})
