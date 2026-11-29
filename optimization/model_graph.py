"""Execute registered operators as a tensor graph; allocation and dispatch stay inside each call."""
class ModelGraph:
    def __init__(self, specification, operators):
        if set(specification)!={"schema_version","inputs","outputs","nodes"} or specification["schema_version"]!=1:
            raise ValueError("invalid model graph schema")
        available=set(specification["inputs"]);ids=set()
        if len(available)!=len(specification["inputs"]):raise ValueError("duplicate graph input")
        for node in specification["nodes"]:
            if set(node)!={"id","operator","inputs","output","shape"} or node["id"] in ids or node["operator"] not in operators:
                raise ValueError("invalid graph node")
            if not set(node["inputs"])<=available or node["output"] in available:
                raise ValueError("missing graph tensor or overwritten value")
            for axis in node["shape"]:
                if set(axis)!={"tensor","axis"} or axis["tensor"] not in available or type(axis["axis"]) is not int or axis["axis"]<0:
                    raise ValueError("invalid graph shape expression")
            ids.add(node["id"]);available.add(node["output"])
        if not set(specification["outputs"])<=available:raise ValueError("unknown graph output")
        self.spec,self.operators=specification,operators
        self.node_ids=ids

    def __call__(self, inputs, *, reference_nodes=()):
        if set(inputs)!=set(self.spec["inputs"]) or not set(reference_nodes)<=self.node_ids:
            raise ValueError("graph call inputs or substitution mask differ from specification")
        values=dict(inputs)
        for node in self.spec["nodes"]:
            shape=tuple(int(values[a["tensor"]].shape[a["axis"]]) for a in node["shape"])
            values[node["output"]]=self.operators[node["operator"]](
                *(values[n] for n in node["inputs"]),shape=shape,use_reference=node["id"] in reference_nodes)
        return {name:values[name] for name in self.spec["outputs"]}
