"""CPU tests, NumPy only: tasks really need three steps, the budget holds, nobody sees the test pairs."""
import random
import unittest

from deep import Atlas, Pixels, bind_colours, depth3_tasks, exhaustive, judge, search


class DeepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks, cls.rejected = depth3_tasks(5, 6)

    def test_tasks_need_three_steps(self):
        for t in self.tasks:
            names, apply = bind_colours(t['train'])
            self.assertFalse(exhaustive(t['train'], names, apply, depth=2)['chain'])
            self.assertEqual(len(exhaustive(t['train'], names, apply, depth=3)['chain']), 3)

    def test_budget_and_no_test_leak(self):
        enc = Pixels()
        for i, t in enumerate(self.tasks):
            names, apply = bind_colours(t['train'])
            atlas = Atlas(enc, names, apply, 1, 8)
            perm = list(names)
            random.Random(i).shuffle(perm)
            for order, mapping in (('blind', None), ('random', None), ('ranked', None),
                                   ('ranked', dict(zip(names, perm)))):
                for budget in (5, 50, 300):
                    r = search(t['train'], names, apply, order, budget, 24, 12, i,
                               atlas if order == 'ranked' else None, mapping)
                    self.assertLessEqual(r['checks'], budget)
                    if r['chain']:  # whatever it returns must fit the examples it was shown
                        grids, target = map(list, zip(*t['train']))
                        for n in r['chain']:
                            grids = apply(n, grids)
                        self.assertEqual(grids, target)
            # the judge only uses test pairs
            self.assertFalse(judge([], t['test'], apply))


if __name__ == '__main__':
    unittest.main()
