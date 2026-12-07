"""Keep upstream scoring imports while delegating execution to independent bwrap sandboxes."""
import os
if os.environ.get('SWAT_GRADING_SOCKET'):
    import sys
    from importlib.machinery import PathFinder
    import grade_client

    class GradingImports:
        def find_spec(self, fullname, path=None, target=None):
            if fullname not in ('src.isolation','score_humaneval'):
                return None
            spec = PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                return None
            original = spec.loader.exec_module
            def load(module):
                original(module)
                if fullname == 'src.isolation':
                    module.probe = grade_client.probe
                    module.evaluate = grade_client.evaluate
                else:
                    module.execute = grade_client.execute
            spec.loader.exec_module = load
            return spec

    sys.meta_path.insert(0, GradingImports())
