# SLSkin M7.2 Project Recovery E2E Report (`M7_2_PROJECT_RECOVERY_E2E_REPORT.md`)

**Branch:** `feat/m7-2-release-acceptance`  
**Modules:** `src/slskin_core/project_io.py`, `tests/test_m7_2_real_world_acceptance.py`

---

## Recovery Scenarios (`test_m7_2_crash_recovery_leftover_tmp_disk_failure_and_corrupted_backup`)

| Scenario | Status | Details |
| --- | --- | --- |
| Normal Save + Backup Creation | **AUTOMATED_TESTED** | `save_project()` creates `project.json.bak` before atomic `os.replace()`. |
| Corrupted `project.json` -> `.bak` Recovery | **AUTOMATED_TESTED** | `load_project()` recovers automatically from `project.json.bak`. |
| Leftover `project.json.tmp` Cleanup | **AUTOMATED_TESTED** | Stale `.tmp` file removed safely without corrupting project. |
| Disk Write Failure (`OSError`) | **AUTOMATED_TESTED** | Original `project.json` remains intact when `os.replace()` fails. |
| Both `project.json` & `.bak` Corrupted | **AUTOMATED_TESTED** | Raises explicit `ProjectRecoveryError` (`已保留原始文件未覆盖`) without silently overwriting user files. |
