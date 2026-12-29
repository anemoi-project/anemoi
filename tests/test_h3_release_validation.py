import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase


path=Path(__file__).resolve().parents[1]/"benchmarks/complete_h3_release_validation.py"
spec=importlib.util.spec_from_file_location("release_validation",path)
validation=importlib.util.module_from_spec(spec);spec.loader.exec_module(validation)


class H3ReleaseValidationTests(TestCase):
    def fixture(self,root,*,tail_verification=False):
        sparse,dense=root/"sparse",root/"dense"
        sparse.mkdir();dense.mkdir()
        def save(directory,name,value):(directory/name).write_text(json.dumps(value))
        for directory,variant in ((sparse,"full"),(dense,"dense_reference")):
            save(directory,"run_config.json",dict(run=directory.name,seed=43,num_frames=362,variant=variant))
            save(directory,"runtime_evidence_rank0.json",dict(initial_hash=["video","audio"]))
        save(sparse,"profile.json",dict(denoise_wall_s=150.,ranks=[dict(attention_cuda_s={"core":20.},communication_cuda_s=0.)]))
        save(dense,"profile.json",dict(denoise_wall_s=300.,peak_allocated_GiB=3.,steps=[dict(denoiser_and_scheduler_cuda_ms=10.)]*49))
        save(sparse,"result.json",dict(records=[dict(decision="ACCEPT",diffusion_step=9),
                                               dict(decision="REJECT",diffusion_step=48 if tail_verification else 10,replay_layers=[1,2,3,4,5])]))
        save(sparse,"native_run_status.json",dict(actual_sparse_mainloop="cudnn",native_sparse_calls=1950,peak_allocated_bytes=2*2**30))
        save(dense,"native_run_status.json",dict(dense_backend="native Torch Flash"))
        phases=["warmup"]*8+["middle"]*39+["tail"]*2
        (sparse/"execution.jsonl").write_text("\n".join(json.dumps(dict(kind="forward_complete",diffusion_step=i+1,phase=p)) for i,p in enumerate(phases)))
        save(root,"quality.json",dict(frames=358))
        return sparse,dense

    def test_full_result_has_correct_scope_and_actual_denominator(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);sparse,dense=self.fixture(root)
            validation.summarize(sparse,dense,root/"summary.json")
            result=json.loads((root/"summary.json").read_text())
            self.assertEqual(result["denoise_speedup"],2.)
            self.assertEqual(result["accept_rate"],.5)
            self.assertEqual(result["replay_count"],1)
            self.assertEqual(result["delivered_frames"],358)
            self.assertEqual(result["H100_acceptance"],"pending")

    def test_verification_in_reserved_tail_is_rejected(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);sparse,dense=self.fixture(root,tail_verification=True)
            with self.assertRaisesRegex(AssertionError,"Dense tail"):
                validation.summarize(sparse,dense,root/"summary.json")
            self.assertFalse((root/"summary.json").exists())

    def test_completed_pilot_never_counts_as_full_generation(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"native_exit.json").write_text('{"returncode":0}')
            (root/"result.json").write_text('{"status":"complete","scheduler_updates":10}')
            with self.assertRaisesRegex(RuntimeError,"full49"):
                validation.wait_exit(root)
