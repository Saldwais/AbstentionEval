"""Regression tests for independent tuning/heldout policy selection."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest
from abstention_eval import Prediction, evaluate_split

ROOT = Path(__file__).parents[1]

def p(id, confidence, correct):
    return Prediction(id, confidence, correct)

class SplitTests(unittest.TestCase):
    def test_threshold_uses_tuning_only(self):
        tune=[p('a', .9, True), p('b', .8, False)]
        holdout=[p('c', .95, False), p('d', .8, True)]
        r=evaluate_split(tune, holdout, target_risk=.2)
        self.assertEqual(r['selected_threshold'], .9)
        self.assertEqual(r['holdout']['policy']['point']['answered'], 1)
        self.assertEqual(r['holdout']['policy']['point']['risk'], 1.0)
        self.assertTrue(r['tuning_constraint_met'])
        self.assertFalse(r['holdout_constraint_met'])
        self.assertEqual(r['threshold_source'], 'tuning_only')
        changed=evaluate_split(tune,[p('x', .95, True),p('y', .99, True)],target_risk=.2)
        self.assertEqual(changed['selected_threshold'], r['selected_threshold'])

    def test_no_eligible_policy_fails_closed_even_at_one(self):
        r=evaluate_split([p('a', 1, False)],[p('b',1,True)],target_risk=0)
        self.assertIsNone(r['selected_threshold'])
        self.assertEqual(r['holdout']['policy']['mode'],'fixed_abstain_all')
        point=r['holdout']['policy']['point']
        self.assertEqual(point['answered'],0)
        self.assertIsNone(point['risk'])
        self.assertIsNone(point['risk_wilson95'])
        self.assertFalse(r['tuning_constraint_met'])
        self.assertFalse(r['holdout_constraint_met'])

    def test_zero_threshold_preserved_as_full_coverage(self):
        r=evaluate_split([p('a',0,True)],[p('b',0,True)],target_risk=0)
        self.assertEqual(r['selected_threshold'],0)
        self.assertEqual(r['holdout']['policy']['point']['coverage'],1)
        self.assertTrue(r['holdout_constraint_met'])

    def test_holdout_empty_accepted_policy_detected(self):
        r=evaluate_split([p('a',.9,True)],[p('b',.1,True)],target_risk=0)
        self.assertTrue(r['tuning_constraint_met'])
        self.assertEqual(r['holdout']['policy']['point']['answered'],0)
        self.assertFalse(r['holdout_constraint_met'])

    def test_holdout_coverage_failure_detected(self):
        r=evaluate_split([p('a',.9,True)],[p('b',.9,True),p('c',.2,True)],
                         target_risk=0,min_coverage=.6)
        self.assertEqual(r['holdout']['policy']['point']['risk'],0)
        self.assertFalse(r['holdout_constraint_met'])

    def test_conservative_uses_heldout_upper_bound(self):
        tune=[p(str(i),1,True) for i in range(100)]
        r=evaluate_split(tune,[p('test',1,True)],target_risk=.1,conservative=True)
        self.assertTrue(r['tuning_constraint_met'])
        self.assertEqual(r['holdout']['policy']['point']['risk'],0)
        self.assertFalse(r['holdout_constraint_met'])

    def test_overlap_after_whitespace_trim(self):
        with self.assertRaisesRegex(ValueError,'overlap'):
            evaluate_split([p('id',.9,True)],[p(' id ',.1,False)],target_risk=.2)

    def test_duplicate_within_each_set(self):
        for tune,hold in (([p('x',.9,True),p(' x ',.9,True)],[p('y',.9,True)]),
                          ([p('x',.9,True)],[p('y',.9,True),p(' y ',.9,True)])):
            with self.subTest(tune=tune,hold=hold), self.assertRaisesRegex(ValueError,'duplicate'):
                evaluate_split(tune,hold,target_risk=.2)

    def test_invalid_inputs(self):
        for tune,hold,risk in (([],[p('x',1,True)],.2),([p('x',1,True)],[],.2),
                               ([{}],[p('x',1,True)],.2),([p('a',1,True)],[{}],.2),
                               ([p('x',1,True)],[p('y',1,True)],None)):
            with self.subTest(tune=tune,hold=hold,risk=risk),self.assertRaises(ValueError):
                evaluate_split(tune,hold,target_risk=risk)

    def test_generators_processed_once(self):
        r=evaluate_split(iter([p('a',1,True)]),iter([p('b',1,True)]),target_risk=0)
        self.assertEqual(r['holdout']['sample_size'],1)

    def cli(self,*args):
        return subprocess.run([sys.executable,'-m','abstention_eval',*map(str,args)],
                              cwd=ROOT,capture_output=True,text=True)
    def test_cli_split_example(self):
        r=self.cli('examples/validation.csv','--target-risk','.1','--heldout','examples/heldout.csv')
        self.assertEqual(r.returncode,0,r.stderr)
        result=json.loads(r.stdout)
        self.assertEqual(result['selected_threshold'],.9)
        self.assertEqual(result['holdout']['policy']['point']['risk'],.25)
        self.assertFalse(result['holdout_constraint_met'])

    def test_cli_requires_target(self):
        for args in ([],['--threshold','.9']):
            r=self.cli('examples/validation.csv','--heldout','examples/heldout.csv',*args)
            self.assertEqual(r.returncode,2)
            self.assertIn('requires --target-risk',r.stderr)

    def test_cli_rejects_same_file_and_does_not_write(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'report.json'
            r=self.cli('examples/validation.csv','--target-risk','.1','--heldout','examples/validation.csv','--output',path)
            self.assertEqual(r.returncode,2)
            self.assertIn('overlap',r.stderr)
            self.assertFalse(path.exists())
