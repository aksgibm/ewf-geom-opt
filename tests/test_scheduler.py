"""Job-scheduler layer (``Source/scheduler.py``): the Slurm and LSF headers,
submit commands and job-id parsing, and the LSF sub-job resources.

Needs only the light CI dependencies (the SQD script test imports sqd_solver).
"""
import os
import tempfile
import unittest

from ewf_geom_opt import resource_probe, scheduler


class TestSelection(unittest.TestCase):
    def test_default_is_slurm(self):
        self.assertEqual(scheduler.get({}).name, "slurm")
        self.assertEqual(scheduler.get(None).name, "slurm")

    def test_lsf_case_insensitive(self):
        self.assertEqual(scheduler.get({"job_scheduler": "LSF"}).name, "lsf")

    def test_unknown_raises(self):
        with self.assertRaises(ValueError):
            scheduler.get({"job_scheduler": "pbs"})

    def test_settings_block(self):
        cfg = {"job_scheduler": "lsf", "lsf": {"poll_interval": 7},
               "slurm": {"poll_interval": 9}}
        self.assertEqual(scheduler.settings(cfg)["poll_interval"], 7)


class TestSlurm(unittest.TestCase):
    sched = scheduler.get({})

    def test_header(self):
        h = self.sched.header("job", "o.out", "o.err",
                              {"partition": "gpu", "gpus_per_node": 2,
                               "extra": {"exclude": "n1,n2"}})
        self.assertEqual(h, "\n".join([
            "#!/bin/bash",
            "#SBATCH --job-name=job",
            "#SBATCH --output=o.out",
            "#SBATCH --error=o.err",
            "#SBATCH --partition=gpu",
            "#SBATCH --gpus-per-node=2",
            "#SBATCH --exclude=n1,n2"]))

    def test_submit(self):
        self.assertEqual(self.sched.submit_command("a.sh"),
                         ["sbatch", "--parsable", "a.sh"])
        self.assertIsNone(self.sched.submit_input("a.sh"))
        self.assertEqual(self.sched.parse_job_id("123;cluster\n"), "123")

    def test_no_traps_and_plain_main_command(self):
        self.assertEqual(self.sched.signal_traps, "")
        self.assertEqual(self.sched.main_command("run"), "run\n")
        self.assertFalse(self.sched.node_checks)


class TestLsf(unittest.TestCase):
    sched = scheduler.get({"job_scheduler": "lsf"})

    def test_header(self):
        h = self.sched.header("job", "o.out", "o.err",
                              {"q": "normal", "W": "60",
                               "R": "rusage[mem=4]",
                               "extra": ["-x"]})
        self.assertEqual(h, "\n".join([
            "#!/bin/bash",
            "#BSUB -J job",
            "#BSUB -oo o.out",
            "#BSUB -eo o.err",
            "#BSUB -q normal",
            "#BSUB -W 60",
            "#BSUB -R rusage[mem=4]",
            "#BSUB -x"]))

    def test_value_quoting(self):
        h = self.sched.header("j", "o", "e", {"R": "select[a] span[ptile=8]"})
        self.assertIn('#BSUB -R "select[a] span[ptile=8]"', h)

    def test_submit(self):
        self.assertEqual(self.sched.submit_command("a.sh"), ["bsub"])
        self.assertEqual(
            self.sched.parse_job_id("Job <4242> is submitted to queue <q>.\n"),
            "4242")
        with self.assertRaises(RuntimeError):
            self.sched.parse_job_id("nothing")

    def test_sub_job_resources(self):
        layout = {"ntasks": 8, "ntasks_per_node": 8, "cpus_per_task": 2,
                  "gpus_per_node": "a100:2"}
        opts = self.sched.sub_job_resources(
            {"q": "normal", "R": "rusage[mem=4]",
             "gpu": "num=9:gmodel=NVIDIAA100_SXM4_80GB"},
            layout, ["badhost"])
        self.assertEqual(opts["n"], 16)
        self.assertEqual(opts["R"],
                         "rusage[mem=4] span[ptile=16] select[hname!=badhost]")
        self.assertEqual(
            opts["gpu"],
            "num=2:mode=shared:j_exclusive=yes:gmodel=NVIDIAA100_SXM4_80GB")


class TestProbeJobId(unittest.TestCase):
    def test_default_and_lsf(self):
        self.assertIn("${SLURM_JOB_ID:-unknown}",
                      resource_probe.probe_block("/tmp/p.jsonl", gpu=False))
        self.assertIn("${LSB_JOBID:-unknown}",
                      resource_probe.probe_block(
                          "/tmp/p.jsonl", gpu=False,
                          job_id_var=scheduler.get(
                              {"job_scheduler": "lsf"}).job_id_var))

    def test_rejects_non_name(self):
        for bad in ("A;B", "é", "1A"):
            with self.assertRaises(ValueError):
                resource_probe.probe_block("/tmp/p.jsonl", job_id_var=bad)


class TestSqdJobScript(unittest.TestCase):
    """The SQD sub-job script takes its header and job-id variable from the
    chosen scheduler."""

    def _script(self, cfg):
        from ewf_geom_opt import sqd_solver
        with tempfile.TemporaryDirectory() as d:
            path = sqd_solver._write_sqd_job_script(
                d, "run", os.path.join(d, "l.log"), os.path.join(d, "s"),
                cfg, "t")
            with open(path) as fh:
                return fh.read()

    def _cfg(self, name, block):
        return {"job_scheduler": name, "proc_type": 1, "gpus_per_batch": 1,
                "cpus_per_gpu": 2, name: block}

    def test_lsf(self):
        s = self._script(self._cfg("lsf", {}))
        self.assertTrue(s.startswith("#!/bin/bash\n#BSUB -J "))
        self.assertIn("${LSB_JOBID:-unknown}", s)
        self.assertNotIn("SLURM_", s)

    def test_slurm(self):
        s = self._script(self._cfg("slurm", {}))
        self.assertTrue(s.startswith("#!/bin/bash\n#SBATCH --job-name="))
        self.assertIn("${SLURM_JOB_ID:-unknown}", s)

    def test_probe_switch_under_lsf(self):
        # the sub-job probe is switched in the sqd block itself
        cfg = self._cfg("lsf", {})
        self.assertIn("_RP_OUT=", self._script(cfg))
        cfg["resource_probe"] = False
        self.assertNotIn("_RP_OUT=", self._script(cfg))


if __name__ == "__main__":
    unittest.main()
